"""Ditto feature store access.

Each segment directory holds, at 25 fps and frame-aligned:
  motion.npy [N, 328] = scale(1) pitch(66) yaw(66) roll(66) translation(3) expression(63) canonical(63)
  audio.npy  [N, 1024] HuBERT features (the same array Ditto uses as conditioning)
Only the 63 expression values (21 keypoints x 3) are used on the motion side.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

import numpy as np

# Column ranges inside motion.npy. "exp" is the mouth/face expression only; "full" is everything
# MotionDiT predicts (scale, pitch, yaw, roll, translation, expression).
MOTION_COLUMNS = {"exp": (202, 265), "full": (0, 265)}
MOTION_WIDTH = 328
WINDOW = 16  # frames, 0.64 s at 25 fps
MAX_SHIFT = 15  # frames, 0.6 s


def identity_of(dataset: str, clip: str) -> str:
    if dataset == "ta2":  # TA2.0: each clip id is its own entry; the character split is done by the dataset's own split
        return clip
    if dataset in ("voxceleb2", "aihub538"):  # VoxCeleb id / AIHub speaker code is the first field
        return clip.split("_")[0]
    match = re.match(r"^(.*?)(\d*)_\d+$", clip)
    if not match:
        return clip
    # HDTF "Radio<N>" clips are different anonymous speakers; for named people the digits
    # only number that person's videos.
    return match.group(1) + match.group(2) if match.group(1) == "Radio" else match.group(1)


@dataclass(frozen=True)
class Segment:
    dataset: str
    clip: str
    identity: str
    motion_path: str
    audio_path: str
    frames: int


def scan(root: str, split: str, datasets: tuple[str, ...]) -> list[Segment]:
    found: list[Segment] = []
    for dataset in datasets:
        base = os.path.join(root, split, dataset)
        if not os.path.isdir(base):
            continue
        for clip in sorted(os.listdir(base)):
            segment_root = os.path.join(base, clip, "segments")
            if not os.path.isdir(segment_root):
                continue
            for name in sorted(os.listdir(segment_root)):
                folder = os.path.join(segment_root, name)
                motion = os.path.join(folder, "motion.npy")
                audio = os.path.join(folder, "audio.npy")
                if not (os.path.isfile(motion) and os.path.isfile(audio)):
                    continue
                if not os.path.isfile(os.path.join(folder, "commit.json")):
                    continue  # segment was never committed by the feature pipeline
                frames = int(np.load(motion, mmap_mode="r").shape[0])  # works for float32 and float16 files
                if frames >= WINDOW + 2 * MAX_SHIFT + 1:
                    found.append(Segment(dataset, clip, identity_of(dataset, clip), motion, audio, frames))
    return found


class Corpus:
    """Motion values held in RAM; HuBERT audio read through memory maps."""

    def __init__(self, segments: list[Segment], cache_path: str | None = None, motion: str = "exp") -> None:
        self.segments = segments
        first, last = MOTION_COLUMNS[motion]
        self.offsets = np.zeros(len(segments) + 1, dtype=np.int64)
        for index, segment in enumerate(segments):
            self.offsets[index + 1] = self.offsets[index] + segment.frames
        total = int(self.offsets[-1])
        if cache_path and os.path.isfile(cache_path):
            cached = np.load(cache_path)
            if cached.shape == (total, last - first):
                self.exp = cached
            else:
                cache_path = None
        if not hasattr(self, "exp"):
            self.exp = np.empty((total, last - first), dtype=np.float32)
            for index, segment in enumerate(segments):
                motion = np.load(segment.motion_path, mmap_mode="r")
                if motion.shape != (segment.frames, MOTION_WIDTH):
                    raise ValueError(f"unexpected motion shape {motion.shape} in {segment.motion_path}")
                self.exp[self.offsets[index]:self.offsets[index + 1]] = motion[:, first:last]
            if cache_path:
                np.save(cache_path, self.exp)
        if not np.isfinite(self.exp).all():
            raise ValueError("non-finite motion values in corpus")
        self._audio: dict[int, np.ndarray] = {}
        # A window start is valid when every shifted audio window stays inside the segment.
        self.valid = np.array([s.frames - WINDOW - 2 * MAX_SHIFT for s in segments], dtype=np.int64)

    def audio(self, index: int) -> np.ndarray:
        mapped = self._audio.get(index)
        if mapped is None:
            mapped = np.load(self.segments[index].audio_path, mmap_mode="r")
            if mapped.shape != (self.segments[index].frames, 1024):
                raise ValueError(f"unexpected audio shape {mapped.shape} in {self.segments[index].audio_path}")
            self._audio[index] = mapped
        return mapped

    def motion_window(self, index: int, start: int) -> np.ndarray:
        base = int(self.offsets[index]) + start
        return self.exp[base:base + WINDOW]

    def audio_span(self, index: int, start: int) -> np.ndarray:
        """Audio covering every shift in [-MAX_SHIFT, MAX_SHIFT] for the window at `start`."""
        return np.asarray(self.audio(index)[start - MAX_SHIFT:start + WINDOW + MAX_SHIFT])

    def statistics(self, held_out: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Mean and std per motion value. `held_out` [segments] marks recordings to leave out of them."""
        values = self.exp
        if held_out is not None and held_out.any():
            keep = np.ones(len(values), dtype=bool)
            for index in np.flatnonzero(held_out):
                keep[self.offsets[index]:self.offsets[index + 1]] = False
            values = values[keep]
        mean = values.mean(axis=0)
        std = values.std(axis=0)
        return mean.astype(np.float32), std.astype(np.float32)


# Shift pools in frames (40 ms each). +-1 frame is left out of training negatives:
# real recordings are not synchronised more precisely than that.
NEAR = np.array([-3, -2, 2, 3])
MID = np.array([-8, -7, -6, -5, -4, 4, 5, 6, 7, 8])
FAR = np.array([-15, -14, -13, -12, -11, -10, -9, 9, 10, 11, 12, 13, 14, 15])


class TrainSampler:
    def __init__(self, corpus: Corpus, seed: int, per_group: int = 2) -> None:
        self.corpus = corpus
        self.rng = np.random.default_rng(seed)
        self.per_group = per_group
        weight = np.sqrt(corpus.valid.astype(np.float64))  # between frame-uniform and clip-uniform
        self.probability = weight / weight.sum()

    def batch(self, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        corpus = self.corpus
        picks = self.rng.choice(len(corpus.segments), size=size, p=self.probability)
        shifts = np.concatenate(
            [
                np.stack([self.rng.choice(pool, size=self.per_group, replace=False) for _ in range(size)])
                for pool in (NEAR, MID, FAR)
            ],
            axis=1,
        )
        candidates = np.concatenate([np.zeros((size, 1), dtype=np.int64), shifts], axis=1)
        motion = np.empty((size, WINDOW, corpus.exp.shape[1]), dtype=np.float32)
        audio = np.empty((size, candidates.shape[1], WINDOW, 1024), dtype=np.float32)
        for row, index in enumerate(picks):
            start = MAX_SHIFT + int(self.rng.integers(0, corpus.valid[index]))
            motion[row] = corpus.motion_window(int(index), start)
            span = corpus.audio_span(int(index), start)
            for column, shift in enumerate(candidates[row]):
                begin = MAX_SHIFT + int(shift)
                audio[row, column] = span[begin:begin + WINDOW]
        return motion, audio, candidates


def evaluation_windows(corpus: Corpus, stride: int, cap: int) -> list[tuple[int, int]]:
    """Deterministic (segment, start) grid; at most `cap` evenly spaced windows per segment."""
    windows: list[tuple[int, int]] = []
    for index in range(len(corpus.segments)):
        starts = np.arange(MAX_SHIFT, MAX_SHIFT + int(corpus.valid[index]), stride)
        if len(starts) > cap:
            starts = starts[np.linspace(0, len(starts) - 1, cap).round().astype(int)]
        windows.extend((index, int(start)) for start in starts)
    return windows
