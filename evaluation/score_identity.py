"""Identity preservation (CSIM): ArcFace cosine similarity between the input photo and the generated frames.

For every clip: the largest face in source.png and in every 5th of the first 250 frames (50 frames) is found and embedded
with insightface's buffalo_l models (SCRFD det_10g detection, ArcFace w600k_r50 recognition); the clip's CSIM is the mean
cosine similarity of the frame embeddings to the photo's embedding, and a model's CSIM is the mean over clips. Higher is
better (1 = the same face embedding). Frames without a detected face are skipped and counted.

Usage: python score_identity.py <video folder> [<video folder> ...] --set korean60|hdtf75 --models <folder containing
       models/buffalo_l> --out identity.json
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

FRAMES, STEP = 250, 5
ROOT = Path(__file__).resolve().parent.parent


def largest(app, bgr):
    faces = app.get(bgr)
    if not faces:
        return None
    face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    return face.normed_embedding


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("videos", type=Path, nargs="+")
    parser.add_argument("--set", default="korean60", choices=["korean60", "hdtf75", "hdtf18", "private"])
    parser.add_argument("--data", type=Path, default=None, help="dataset folder when it is not under dataset/<set> (hidden private test)")
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("identity.json"))
    args = parser.parse_args()
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="buffalo_l", root=str(args.models), allowed_modules=["detection", "recognition"],
                       providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))
    data = args.data or ROOT / "dataset" / args.set
    cases = json.loads((data / "cases.json").read_text("utf-8"))
    photos = {c["slug"]: largest(app, cv2.imread(str(data / "inputs" / c["slug"] / "source.png"))) for c in cases}
    result = json.loads(args.out.read_text("utf-8")) if args.out.is_file() else {}
    for folder in args.videos:
        started, per_clip, missed, problems = time.time(), {}, 0, []
        for c in cases:
            ref = photos[c["slug"]]
            capture = cv2.VideoCapture(str(folder / f"{c['slug']}.mp4"))
            sims, index = [], 0
            while index < FRAMES:
                ok, frame = capture.read()
                if not ok:
                    break
                if index % STEP == 0:
                    emb = largest(app, frame)
                    if emb is None:
                        missed += 1
                    else:
                        sims.append(float(np.dot(ref, emb)))
                index += 1
            capture.release()
            if ref is None or not sims:
                problems.append(f"{c['slug']}: no face")
                continue
            per_clip[c["slug"]] = round(float(np.mean(sims)), 4)
        result[folder.name] = {"set": args.set, "csim": round(float(np.mean(list(per_clip.values()))), 4) if per_clip else None,
                               "clips": len(per_clip), "frames_without_face": missed, "problems": problems, "per_clip": per_clip}
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), "utf-8")
        print(f"{folder.name}: CSIM {result[folder.name]['csim']}  ({len(per_clip)} clips, {missed} frames without a face, "
              f"{time.time() - started:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
