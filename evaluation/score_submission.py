"""Scores a KoNet challenge submission: the generated videos of one set (default: the 60 clips of the public Korean
development set, dataset/korean60).

Judge: the classic SyncNet (syncnet_v2.model, Chung & Zisserman 2016). The ranking value is Sync-C as in the papers
(best audio shift within +-15 frames); the values read without shifting the audio (@0) are recorded next to it.
Per clip it records
  c_min, d_min    Sync-C / Sync-D as in the papers (syncnet_python): median minus smallest / smallest value of the clip's
                  mean lip-audio distance over audio shifts of -15..+15 frames (the ranking uses c_min)
  c0, d0          Sync-C@0 / Sync-D@0: median minus in-time value / in-time value of the clip's mean lip-audio
                  distance over audio shifts -15..+15 frames (shifted audio outside the clip counts as zeros, as in
                  syncnet_python)
  offset          the shift where the distance is smallest (0 = mouth in time)
  win1..win3      share of 5-frame windows whose in-time distance beats BOTH the audio shifted by -d and +d frames
                  (d = 1, 2, 3 frames = 40, 80, 120 ms; a tie within 1e-6 counts as a loss)
  margin1..3      mean of min(distance at -d, distance at +d) - in-time distance over those windows
  random          mean win (tie = 0.5) of the in-time distance against the 12 shifts +-1, 2, 3, 4, 6, 8 frames
  follow, closure, range
                  mouth opening from 68 face landmarks (face_alignment 2D-FAN) against the real recording's opening
                  (dataset/korean60/reference_mouth.npz): best correlation within +-5 frames, share of the
                  recording's mouth closures during speech that are also closed, movement range relative to the recording

Usage:
  python evaluation/score_submission.py <video folder> --name "<team / method>" [--out result.json] [--cpu]
  <video folder> holds <slug>.mp4 for every clip in dataset/korean60/cases.json: 25 fps, at least 250 frames
  (frames after 250 are ignored), one face. The video's own audio is ignored; the clip's audio.wav is used.
  --set hdtf75 scores the English HDTF set (dataset/hdtf75) the same way.
  --set private --data <folder> is what the organizer's grader runs on the hidden private test (the official ranking);
  that folder (cases.json, inputs/, reference_mouth.npz) exists only on the grader and is never released.
Needs: evaluation/judge/syncnet_v2.model (python evaluation/download_judge.py) and the inputs unpacked to
dataset/korean60/inputs (python evaluation/unpack_inputs.py).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy import signal
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "evaluation" / "third_party"))
import python_speech_features  # noqa: E402
from syncnet_model import S as SyncNet  # noqa: E402

DATA = ROOT / "dataset" / "korean60"
JUDGE = ROOT / "evaluation" / "judge" / "syncnet_v2.model"
SHIFT, EPS, FRAMES = 15, 1e-6, 250
RANDOM_SHIFTS = (1, 2, 3, 4, 6, 8)


def read_frames(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, bgr = capture.read()
        if not ok:
            break
        frames.append(bgr)
    capture.release()
    return frames


def face_crops(detector, frames: list[np.ndarray]) -> tuple[np.ndarray, float]:
    """S3FD on every frame at 1/4 size, median-filtered box, 224x224 crops (the syncnet_python pipeline)."""
    boxes = []
    for bgr in frames:
        small = cv2.resize(bgr, None, fx=0.25, fy=0.25)
        found = [b for b in detector.detect_from_image(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)) if b[-1] >= 0.9]
        boxes.append(np.asarray(max(found, key=lambda b: b[-1])[:4]) / 0.25 if found else None)
    have = [i for i, b in enumerate(boxes) if b is not None]
    if not have:
        raise RuntimeError("no face found")
    filled = np.stack([boxes[min(have, key=lambda j: abs(j - i))] for i in range(len(boxes))])
    size = signal.medfilt(np.maximum(filled[:, 3] - filled[:, 1], filled[:, 2] - filled[:, 0]) / 2, kernel_size=13)
    centre_x = signal.medfilt((filled[:, 0] + filled[:, 2]) / 2, kernel_size=13)
    centre_y = signal.medfilt((filled[:, 1] + filled[:, 3]) / 2, kernel_size=13)
    scale, crops = 0.40, []
    for index, bgr in enumerate(frames):
        half = size[index]
        pad = int(half * (1 + 2 * scale))
        padded = np.pad(bgr, ((pad, pad), (pad, pad), (0, 0)), "constant", constant_values=110)
        y, x = centre_y[index] + pad, centre_x[index] + pad
        face = padded[int(y - half):int(y + half * (1 + 2 * scale)), int(x - half * (1 + scale)):int(x + half * (1 + scale))]
        crops.append(cv2.resize(face, (224, 224)))
    return np.stack(crops), len(have) / len(frames)


@torch.inference_mode()
def distances(network, crops: np.ndarray, audio: np.ndarray, device: str) -> tuple[np.ndarray, np.ndarray]:
    """[windows, 31] lip-audio distances (audio outside the clip = zero features) and the mask of real partners."""
    mfcc = np.stack([np.array(row) for row in zip(*python_speech_features.mfcc(audio, 16000))])
    sound = torch.from_numpy(mfcc[None, None].astype(np.float32))
    video = torch.from_numpy(crops.astype(np.float32)).permute(3, 0, 1, 2)[None]
    last = min(len(crops), len(audio) // 640) - 5
    seen, heard = [], []
    for begin in range(0, last, 20):
        rows = range(begin, min(last, begin + 20))
        seen.append(network.forward_lip(torch.cat([video[:, :, r:r + 5] for r in rows]).to(device)).cpu())
        heard.append(network.forward_aud(torch.cat([sound[:, :, :, r * 4:r * 4 + 20] for r in rows]).to(device)).cpu())
    seen, heard = torch.cat(seen), torch.cat(heard)
    padded = torch.nn.functional.pad(heard, (0, 0, SHIFT, SHIFT))
    table = torch.stack([torch.nn.functional.pairwise_distance(seen[[i]].repeat(2 * SHIFT + 1, 1), padded[i:i + 2 * SHIFT + 1])
                         for i in range(len(seen))]).numpy()
    index = np.arange(len(seen))[:, None] + np.arange(-SHIFT, SHIFT + 1)[None]
    return table, (index >= 0) & (index < len(seen))


def sync_measures(table: np.ndarray, valid: np.ndarray) -> dict[str, float]:
    curve = table.mean(0)
    best = int(curve.argmin())
    out = dict(c0=float(np.median(curve) - curve[SHIFT]), d0=float(curve[SHIFT]), c_min=float(np.median(curve) - curve[best]),
               d_min=float(curve[best]), offset=best - SHIFT, curve=[round(float(v), 4) for v in curve])
    centre, rank = table[:, SHIFT], []
    for d in RANDOM_SHIFTS:
        minus, plus = table[:, SHIFT - d], table[:, SHIFT + d]
        both = valid[:, SHIFT - d] & valid[:, SHIFT + d]
        if d <= 3:
            out[f"win{d}"] = float(((centre < minus - EPS) & (centre < plus - EPS))[both].mean())
            out[f"margin{d}"] = float((np.minimum(minus, plus) - centre)[both].mean())
        for other, ok in ((minus, valid[:, SHIFT - d]), (plus, valid[:, SHIFT + d])):
            gap = other[ok] - centre[ok]
            rank.append(np.where(gap > EPS, 1.0, np.where(gap < -EPS, 0.0, 0.5)).mean())
    out["random"] = float(np.mean(rank))
    return out


def opening(points: np.ndarray) -> np.ndarray:
    eyes = np.linalg.norm(points[:, 36:42].mean(1) - points[:, 42:48].mean(1), axis=1)
    gap = np.mean([np.linalg.norm(points[:, a] - points[:, b], axis=1) for a, b in ((61, 67), (62, 66), (63, 65))], axis=0)
    values = gap / eyes
    good = ~np.isnan(values)
    if good.any() and not good.all():
        values = np.interp(np.arange(len(values)), np.flatnonzero(good), values[good])
    return values


def best_corr(a: np.ndarray, b: np.ndarray, reach: int = 5) -> float:
    out = []
    for lag in range(-reach, reach + 1):
        x, y = (a[:len(a) - lag], b[lag:]) if lag >= 0 else (a[-lag:], b[:lag])
        out.append(np.corrcoef(x, y)[0, 1] if x.std() > 1e-9 and y.std() > 1e-9 else 0.0)
    return float(max(out))


def spread(x: np.ndarray) -> float:
    return float(np.percentile(x, 95) - np.percentile(x, 5))


def loudness(audio: np.ndarray, frames: int) -> np.ndarray:
    wave = (audio.astype(np.float32) / 32768.0)[:frames * 640]
    wave = np.pad(wave, (0, frames * 640 - len(wave)))
    return 10 * np.log10((wave.reshape(frames, 640) ** 2).mean(1) + 1e-10)


def mouth_measures(aligner, frames: list[np.ndarray], real: np.ndarray, sound: np.ndarray) -> dict[str, float]:
    points = np.full((len(frames), 68, 2), np.nan, np.float32)
    box = None
    for index, bgr in enumerate(frames):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if index % 5 == 0:
            found = [b for b in aligner.face_detector.detect_from_image(rgb.copy()) if b[-1] >= 0.8]
            if found:
                box = max(found, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        if box is None:
            continue
        marks = aligner.get_landmarks_from_image(rgb, detected_faces=[box])
        if marks:
            points[index] = marks[0][:, :2]
    own = opening(points.astype(np.float64))
    low = np.percentile(real, 5) + 0.15 * spread(real)
    loud = sound > np.percentile(sound, 40)
    closed = np.flatnonzero((real[1:-1] <= low) & (real[1:-1] <= real[:-2]) & (real[1:-1] <= real[2:]) & loud[1:-1]) + 1
    scaled = (own - np.percentile(own, 5)) / max(spread(own), 1e-9)
    out = dict(follow=best_corr(own, real), range=spread(own) / spread(real))
    if len(closed):
        out["closure"] = float(np.mean([scaled[max(0, t - 1):t + 2].min() <= 0.25 for t in closed]))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("videos", type=Path)
    parser.add_argument("--name", required=True, help="team and method name shown on the leaderboard")
    parser.add_argument("--out", type=Path, default=Path("result.json"))
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--no-mouth", action="store_true", help="skip the landmark measures (faster)")
    parser.add_argument("--data", type=Path, default=None,
                        help="dataset folder (cases.json, inputs/) when it is not under dataset/<set>, e.g. the hidden private test on the grader")
    parser.add_argument("--set", default="korean60", choices=["korean60", "hdtf75", "hdtf18", "private"],
                        help="evaluation set: korean60 (main leaderboard) or hdtf75 (English HDTF leaderboard); hdtf18 = its first 18 clips")
    args = parser.parse_args()
    data = args.data or ROOT / "dataset" / args.set
    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    cases = json.loads((data / "cases.json").read_text("utf-8"))
    reference = {}
    if (data / "reference_mouth.npz").is_file():
        with np.load(data / "reference_mouth.npz") as pack:
            reference = {str(s): o.astype(np.float64) for s, o in zip(pack["slug"], pack["opening"])}
    network = SyncNet(num_layers_in_fc_layers=1024).to(device).eval()
    state = network.state_dict()
    for key, value in torch.load(JUDGE, map_location="cpu", weights_only=True).items():
        state[key].copy_(value)
    from face_alignment.detection.sfd.sfd_detector import SFDDetector
    detector = SFDDetector(device)
    aligner = None
    if not args.no_mouth:
        import face_alignment
        kind = face_alignment.LandmarksType.TWO_D if hasattr(face_alignment.LandmarksType, "TWO_D") else face_alignment.LandmarksType._2D
        aligner = face_alignment.FaceAlignment(kind, device=device, face_detector="sfd", flip_input=False)
    clips, problems, started = {}, [], time.time()
    for number, case in enumerate(cases, 1):
        slug = case["slug"]
        path = args.videos / f"{slug}.mp4"
        if not path.is_file():
            problems.append(f"{slug}: video missing")
            continue
        frames = read_frames(path)
        if len(frames) < FRAMES:
            problems.append(f"{slug}: {len(frames)} frames, need {FRAMES}")
            continue
        frames = frames[:FRAMES]
        rate, audio = wavfile.read(data / "inputs" / slug / "audio.wav")
        assert rate == 16000, (slug, rate)
        try:
            crops, share = face_crops(detector, frames)
        except RuntimeError as error:
            problems.append(f"{slug}: {error}")
            continue
        table, valid = distances(network, crops, audio, device)
        row = dict(speaker=case["speaker"], face_found=round(share, 3), **sync_measures(table, valid))
        if aligner is not None and slug in reference:
            row.update(mouth_measures(aligner, frames, reference[slug], loudness(audio, len(reference[slug]))))
        clips[slug] = row
        print(f"[{number:2d}/{len(cases)}] {slug}  Sync-C {row['c_min']:.2f}  Sync-D {row['d_min']:.2f}  (@0 {row['c0']:.2f} / {row['d0']:.2f}, {time.time() - started:.0f} s)", flush=True)
    result = dict(name=args.name, set=args.set, judge="syncnet_v2.model", scored=time.strftime("%Y-%m-%d"),
                  complete=not problems, problems=problems, clips=clips)
    args.out.write_text(json.dumps(result, ensure_ascii=False), "utf-8")
    if clips:
        mean = lambda key: np.mean([c[key] for c in clips.values() if key in c])  # noqa: E731
        print(f"== {len(clips)}/{len(cases)} clips  Sync-C {mean('c_min'):.3f}  Sync-D {mean('d_min'):.3f}  Sync-C@0 {mean('c0'):.3f}  Sync-D@0 {mean('d0'):.3f}  80ms win {100 * mean('win2'):.1f}%  -> {args.out}")
    for line in problems:
        print("problem:", line)


if __name__ == "__main__":
    main()
