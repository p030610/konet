from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch

from .data import MAX_SHIFT, WINDOW
from .model import MotionSyncNet

SHIFTS = np.arange(-MAX_SHIFT, MAX_SHIFT + 1)
CENTER = MAX_SHIFT
MotionEdit = Callable[[torch.Tensor], torch.Tensor]


@torch.no_grad()
def score_windows(
    model: MotionSyncNet, source, windows: list[tuple[int, int]], chunk: int = 64, edit: MotionEdit | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns scores [N, 31] (cosine at every shift), motion embeddings [N, D], audio embeddings [N, 31, D].

    `source` is a DeviceCorpus or HostCorpus. `edit` optionally alters the motion before scoring.
    """
    model.eval()
    scores, motion_embeddings, audio_embeddings = [], [], []
    for begin in range(0, len(windows), chunk):
        part = windows[begin:begin + chunk]
        motion, spans = source.fetch(part)
        if edit is not None:
            motion = edit(motion)
        shifted = spans.unfold(1, WINDOW, 1).permute(0, 1, 3, 2)  # [n, 31, WINDOW, 1024]
        m = model.embed_motion(motion)
        a = model.embed_audio(shifted.flatten(0, 1)).view(len(part), len(SHIFTS), -1)
        scores.append(torch.einsum("nd,nsd->ns", m, a).cpu().numpy())
        motion_embeddings.append(m.cpu().numpy())
        audio_embeddings.append(a.cpu().numpy())
    return np.concatenate(scores), np.concatenate(motion_embeddings), np.concatenate(audio_embeddings)


def _pair_rank(scores: np.ndarray, shift: int) -> float:
    """How often the in-sync audio outscores the audio moved by +-shift frames (ties count as losses)."""
    wins = scores[:, [CENTER]] > scores[:, [CENTER - shift, CENTER + shift]]
    return float(wins.mean())


def summarise(scores: np.ndarray, segment_ids: np.ndarray) -> dict[str, float]:
    best = SHIFTS[scores.argmax(axis=1)]
    out = {
        "windows": int(len(scores)),
        "rank_40ms": _pair_rank(scores, 1),
        "rank_80ms": _pair_rank(scores, 2),
        "rank_160ms": _pair_rank(scores, 4),
        "rank_320ms": _pair_rank(scores, 8),
        "rank_600ms": _pair_rank(scores, 15),
        "rank_mean_80_to_600ms": float(np.mean([_pair_rank(scores, k) for k in range(2, MAX_SHIFT + 1)])),
        "window_offset_exact": float((best == 0).mean()),
        "window_offset_within_40ms": float((np.abs(best) <= 1).mean()),
    }
    # Standard SyncNet practice: average the score curve over a clip, then read off the offset.
    clip_best = []
    for segment in np.unique(segment_ids):
        curve = scores[segment_ids == segment].mean(axis=0)
        clip_best.append(SHIFTS[curve.argmax()])
    clip_best = np.array(clip_best)
    out["clips"] = int(len(clip_best))
    out["clip_offset_exact"] = float((clip_best == 0).mean())
    out["clip_offset_within_40ms"] = float((np.abs(clip_best) <= 1).mean())
    out["clip_offset_mean_frames"] = float(clip_best.mean())
    return out


def evaluate(
    model: MotionSyncNet, source, windows: list[tuple[int, int]], seed: int = 0, edit: MotionEdit | None = None
) -> dict[str, dict[str, float]]:
    scores, motion_embeddings, audio_embeddings = score_windows(model, source, windows, edit=edit)
    segment_ids = np.array([index for index, _ in windows])
    datasets = np.array([source.segments[index].dataset for index, _ in windows])
    report = {"all": summarise(scores, segment_ids)}
    for dataset in np.unique(datasets):
        mask = datasets == dataset
        report[str(dataset)] = summarise(scores[mask], segment_ids[mask])
    # Control: pair every audio with motion from a different window. A model that really reads
    # the motion should fall to chance (0.5) here.
    permutation = np.random.default_rng(seed).permutation(len(windows))
    swapped = np.einsum("nd,nsd->ns", motion_embeddings[permutation], audio_embeddings)
    report["control_swapped_motion"] = {
        "rank_160ms": _pair_rank(swapped, 4),
        "rank_320ms": _pair_rank(swapped, 8),
    }
    return report
