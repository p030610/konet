"""Image and video quality against the real recordings: FID (frames) and FVD (16-frame windows), on face crops.

Every video (generated or real) goes through the same steps:
  face box   S3FD (the detector of score_submission.py) every 5th frame, largest face, boxes held between detections and
             smoothed over 9 frames; square crop of 1.4 x the box side around its centre (cheeks, chin and hair in view)
  FID        all 250 frames, crop scaled to 299 x 299, Inception-v3 pool features (the pytorch-fid network and weights);
             Frechet distance between the features of a model's frames and those of the set's real recordings
  FVD        non-overlapping 16-frame windows (15 per clip), crop scaled to 224 x 224, I3D features (the TorchScript I3D of
             StyleGAN-V / DIGAN, i3d_torchscript.pt); Frechet distance to the real recordings' windows
Lower is better for both. Face crops keep the comparison about the face: the models frame their output differently
(whole photo, face crop, 512 or 256 pixels), which would otherwise dominate the score.

Usage:
  python score_quality.py <real video folder> <generated video folder> [<generated video folder> ...] --set korean60
         --i3d i3d_torchscript.pt --out quality.json
The real folder's features are cached next to --out (<set>-real-features.npz) and reused.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy import linalg

FRAMES, WINDOW = 250, 16
ROOT = Path(__file__).resolve().parent.parent


def read_frames(path: Path) -> list[np.ndarray]:
    capture, frames = cv2.VideoCapture(str(path)), []
    while len(frames) < FRAMES:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    return frames


def face_boxes(detector, frames: list[np.ndarray]) -> np.ndarray:
    boxes, last = [], None
    for index, bgr in enumerate(frames):
        if index % 5 == 0:
            found = [b for b in detector.detect_from_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).copy()) if b[-1] >= 0.8]
            if found:
                last = max(found, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))[:4]
        boxes.append(last)
    if all(b is None for b in boxes):
        raise RuntimeError("no face found")
    first = next(b for b in boxes if b is not None)
    boxes = np.array([first if b is None else b for b in boxes], dtype=np.float64)
    kernel = np.ones(9) / 9
    padded = np.pad(boxes, ((4, 4), (0, 0)), mode="edge")
    return np.stack([np.convolve(padded[:, c], kernel, mode="valid") for c in range(4)], 1)


def crops(frames: list[np.ndarray], boxes: np.ndarray, size: int) -> np.ndarray:
    out = []
    for bgr, (x1, y1, x2, y2) in zip(frames, boxes):
        cx, cy, side = (x1 + x2) / 2, (y1 + y2) / 2, 1.4 * max(x2 - x1, y2 - y1)
        h, w = bgr.shape[:2]
        pad = int(side)
        big = cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
        x0, y0 = int(round(cx - side / 2)) + pad, int(round(cy - side / 2)) + pad
        face = big[y0:y0 + int(side), x0:x0 + int(side)]
        out.append(cv2.resize(cv2.cvtColor(face, cv2.COLOR_BGR2RGB), (size, size), interpolation=cv2.INTER_AREA))
    return np.stack(out)


def frechet(a: np.ndarray, b: np.ndarray) -> float:
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean, _ = linalg.sqrtm(s1.dot(s2), disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(s1.shape[0]) * 1e-6
        covmean = linalg.sqrtm((s1 + offset).dot(s2 + offset))
    covmean = covmean.real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


class Features:
    def __init__(self, i3d_path: Path, device: str):
        from face_alignment.detection.sfd.sfd_detector import SFDDetector
        from pytorch_fid.inception import InceptionV3
        self.device = device
        self.detector = SFDDetector(device)
        self.inception = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device).eval()
        self.i3d = torch.jit.load(str(i3d_path)).to(device).eval()

    @torch.no_grad()
    def video(self, path: Path) -> tuple[np.ndarray, np.ndarray]:
        frames = read_frames(path)
        if len(frames) < FRAMES:
            raise RuntimeError(f"{len(frames)} frames, need {FRAMES}")
        boxes = face_boxes(self.detector, frames)
        f299 = torch.from_numpy(crops(frames, boxes, 299)).permute(0, 3, 1, 2).float().div(255)
        fid = torch.cat([self.inception(f299[i:i + 50].to(self.device))[0].flatten(1) for i in range(0, len(f299), 50)]).cpu().numpy()
        f224 = torch.from_numpy(crops(frames, boxes, 224)).float()  # [T, 224, 224, 3], 0..255
        clips = [f224[s:s + WINDOW] for s in range(0, FRAMES - WINDOW + 1, WINDOW)]
        video = torch.stack(clips).permute(0, 4, 1, 2, 3).div(127.5).sub(1)  # [N, 3, 16, 224, 224], -1..1
        fvd = self.i3d(video.to(self.device), rescale=False, resize=False, return_features=True).cpu().numpy()
        return fid, fvd

    def folder(self, folder: Path, slugs: list[str]) -> tuple[np.ndarray, np.ndarray, list[str]]:
        fids, fvds, problems = [], [], []
        for slug in slugs:
            try:
                a, b = self.video(folder / f"{slug}.mp4")
                fids.append(a)
                fvds.append(b)
            except (RuntimeError, OSError) as error:
                problems.append(f"{slug}: {error}")
        return np.concatenate(fids), np.concatenate(fvds), problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("real", type=Path)
    parser.add_argument("generated", type=Path, nargs="+")
    parser.add_argument("--set", default="korean60", choices=["korean60", "hdtf75", "hdtf18", "private"])
    parser.add_argument("--data", type=Path, default=None, help="dataset folder when it is not under dataset/<set> (hidden private test)")
    parser.add_argument("--i3d", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("quality.json"))
    args = parser.parse_args()
    slugs = [c["slug"] for c in json.loads(((args.data or ROOT / "dataset" / args.set) / "cases.json").read_text("utf-8"))]
    features = Features(args.i3d, "cuda" if torch.cuda.is_available() else "cpu")
    cache = args.out.with_name(f"{args.set}-real-features.npz")
    if cache.is_file():
        with np.load(cache) as pack:
            real_fid, real_fvd = pack["fid"], pack["fvd"]
    else:
        real_fid, real_fvd, problems = features.folder(args.real, slugs)
        assert not problems, problems
        np.savez(cache, fid=real_fid, fvd=real_fvd)
    result = json.loads(args.out.read_text("utf-8")) if args.out.is_file() else {}
    for folder in args.generated:
        started = time.time()
        fid, fvd, problems = features.folder(folder, slugs)
        result[folder.name] = {"set": args.set, "fid": round(frechet(fid, real_fid), 3), "fvd": round(frechet(fvd, real_fvd), 3),
                               "frames": int(len(fid)), "windows": int(len(fvd)), "problems": problems}
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), "utf-8")
        print(f"{folder.name}: FID {result[folder.name]['fid']:.2f}  FVD {result[folder.name]['fvd']:.2f}  "
              f"({len(fid)} frames, {len(fvd)} windows, {len(problems)} problems, {time.time() - started:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
