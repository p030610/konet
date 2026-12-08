"""Fine-tune Ditto's MotionDiT with and without our sync model as an extra loss, and measure lip sync of what it generates.

A lean stand-in for the full training framework, for a controlled comparison: both arms start from the same
MotionDiT weights, see the same batches (same seed) and use the same motion loss; the only difference is
`--sync-weight`. Nothing under the Ditto folder is written.

Data: Ditto feature folders (motion.npy [N,328], audio.npy [N,1024], emotion.npy [N,8], eye_open.npy [N,2],
eye_ball.npy [N,3,2]). For Korean recordings the three condition files live in a parallel tree (--korean-cond).

Sync loss: for 16-frame windows of the predicted clean motion, the audio window at the same position must
score higher than every other audio window of the same 80-frame clip (more than one frame away). The score is
our MotionSyncNet's; several sync models are averaged. Weighted per sample by how much signal the noisy
input still had, and applied only where the audio condition was not dropped.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from korean_score import load_model
from msync.data import WINDOW

FRAMES = 80
PARTS = ((0, 1), (1, 67), (67, 133), (133, 199), (199, 202), (202, 265))
EXPRESSION = 202


def folders(root: str, split: str, dataset: str) -> list[tuple[str, str, str]]:
    """(recording name, folder with motion/audio, dataset)."""
    base = os.path.join(root, split, dataset)
    found = []
    for clip in sorted(os.listdir(base)) if os.path.isdir(base) else []:
        segment_root = os.path.join(base, clip, "segments")
        for name in sorted(os.listdir(segment_root)) if os.path.isdir(segment_root) else []:
            folder = os.path.join(segment_root, name)
            if os.path.isfile(os.path.join(folder, "commit.json")):
                found.append((clip, folder, dataset))
    return found


class Clips:
    """All recordings on the device; batches are cut by indexing."""

    def __init__(self, items: list[tuple[str, str, str]], device: torch.device, korean_cond: str = "",
                 split: str = "train") -> None:
        self.names, self.datasets = [], []
        motion, audio, emotion, eye_open, eye_ball, lengths = [], [], [], [], [], []
        for clip, folder, dataset in items:
            m = np.load(os.path.join(folder, "motion.npy"))
            a = np.load(os.path.join(folder, "audio.npy"))
            side = folder
            if dataset == "aihub538":
                side = os.path.join(korean_cond, split, dataset, clip)
            if not os.path.isfile(os.path.join(side, "eye_open.npy")):
                continue
            e = np.load(os.path.join(side, "emotion.npy"))
            o = np.load(os.path.join(side, "eye_open.npy"))
            b = np.load(os.path.join(side, "eye_ball.npy")).reshape(-1, 6)
            count = min(len(m), len(a), len(e), len(o), len(b))
            if count < FRAMES + 2:
                continue
            motion.append(torch.from_numpy(m[:count].astype(np.float32)))
            audio.append(torch.from_numpy(a[:count].astype(np.float16)))
            emotion.append(torch.from_numpy(e[:count].astype(np.float32)))
            eye_open.append(torch.from_numpy(o[:count].astype(np.float32)))
            eye_ball.append(torch.from_numpy(b[:count].astype(np.float32)))
            lengths.append(count)
            self.names.append(clip)
            self.datasets.append(dataset)
        if not lengths:
            raise SystemExit("no usable recordings")
        self.device = device
        self.lengths = torch.tensor(lengths, device=device)
        self.offsets = torch.cat([torch.zeros(1, dtype=torch.long), torch.tensor(lengths).cumsum(0)]).to(device)
        self.motion = torch.cat(motion).to(device)
        self.audio = torch.cat(audio).to(device)
        self.emotion = torch.cat(emotion).to(device)
        self.eye_open = torch.cat(eye_open).to(device)
        self.eye_ball = torch.cat(eye_ball).to(device)
        for name, value in (("motion", self.motion), ("emotion", self.emotion), ("eye_open", self.eye_open), ("eye_ball", self.eye_ball)):
            if not bool(torch.isfinite(value).all()):
                raise SystemExit(f"non-finite {name} values")
        self.steps = torch.arange(FRAMES, device=device)
        self.set_share(None)

    def set_shares(self, shares: dict[str, float]) -> dict[str, float]:
        """Fixed parts of all draws for the named datasets; the other datasets split the rest by size."""
        weight = (self.lengths - FRAMES - 1).double()
        rest = 1.0 - sum(shares.values())
        if rest < 0:
            raise SystemExit("dataset shares add up to more than 1")
        named = torch.zeros(len(self.datasets), dtype=torch.bool, device=self.device)
        for name, share in shares.items():
            mask = torch.tensor([d == name for d in self.datasets], device=self.device)
            if not bool(mask.any()):
                raise SystemExit(f"no recordings of dataset {name}")
            weight[mask] *= share / weight[mask].sum()
            named |= mask
        if bool((~named).any()):
            weight[~named] *= rest / weight[~named].sum()
        self.probability = (weight / weight.sum()).float()
        return {name: float(self.probability[torch.tensor([d == name for d in self.datasets], device=self.device)].sum())
                for name in sorted(set(self.datasets))}

    def set_share(self, korean_share: float | None) -> dict[str, float]:
        """Chance of drawing a recording: by its number of clips; with korean_share, Korean gets that part of
        all draws and the English sets split the rest by size."""
        weight = (self.lengths - FRAMES - 1).double()
        korean = torch.tensor([d == "aihub538" for d in self.datasets], device=self.device)
        if korean_share is not None:
            if not bool(korean.any()) or bool(korean.all()):
                raise SystemExit("a Korean share needs both Korean and English recordings")
            weight[korean] *= korean_share / weight[korean].sum()
            weight[~korean] *= (1 - korean_share) / weight[~korean].sum()
        self.probability = (weight / weight.sum()).float()
        return {name: float(self.probability[torch.tensor([d == name for d in self.datasets], device=self.device)].sum())
                for name in sorted(set(self.datasets))}

    def hours(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for dataset, length in zip(self.datasets, self.lengths.tolist()):
            out[dataset] = out.get(dataset, 0.0) + length / 25 / 3600
        return out

    def cut(self, recording: torch.Tensor, start: torch.Tensor, canonical_frame: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Same construction as the training framework: scale is stored minus one, emotion is the clip mean,
        the reference face shape (63 values) comes from one frame of the same recording."""
        base = self.offsets[recording] + start
        rows = base[:, None] + self.steps
        motion = self.motion[rows][..., :265].clone()
        motion[..., 0] -= 1.0
        preceding = self.motion[base - 1][..., :265].clone()
        preceding[..., 0] -= 1.0
        emotion = self.emotion[rows].mean(dim=1, keepdim=True).expand(-1, FRAMES, -1)
        canonical = self.motion[self.offsets[recording] + canonical_frame][:, None, 265:328].expand(-1, FRAMES, -1)
        conditioning = torch.cat([self.audio[rows].float(), emotion, self.eye_open[rows], self.eye_ball[rows], canonical], dim=-1)
        return motion, preceding, conditioning

    def find_closed(self, readout_path: str, per: int = 8) -> None:
        """Per recording, `per` rows (global indices) among its most closed-mouth frames: the lowest tenth of the
        lip-point part of the TA2.0 opening readout (npz with dims, mean, scale, weights over the 63 expression values)."""
        with np.load(readout_path) as readout:
            dims = torch.as_tensor(readout["dims"], device=self.device).long() + EXPRESSION
            mean, scale, weights = (torch.as_tensor(readout[k], device=self.device).float() for k in ("mean", "scale", "weights"))
        score = (((self.motion[:, dims] - mean) / scale) @ weights).cpu().numpy()
        closed = []
        for index, length in enumerate(self.lengths.tolist()):
            begin = int(self.offsets[index])
            order = np.argsort(score[begin:begin + length])[:max(per, length // 10)]
            closed.append(begin + np.sort(order)[np.linspace(0, len(order) - 1, per).round().astype(int)])
        self.closed = torch.as_tensor(np.stack(closed), device=self.device).long()

    def find_closed_starts(self, readout_path: str, per: int = 8) -> None:
        """Per recording, `per` rows (global indices) among its most closed-mouth frames that a full window can follow
        (local position <= length - FRAMES - 2), by the same readout as find_closed."""
        with np.load(readout_path) as readout:
            dims = torch.as_tensor(readout["dims"], device=self.device).long() + EXPRESSION
            mean, scale, weights = (torch.as_tensor(readout[k], device=self.device).float() for k in ("mean", "scale", "weights"))
        score = (((self.motion[:, dims] - mean) / scale) @ weights).cpu().numpy()
        rows = []
        for index, length in enumerate(self.lengths.tolist()):
            begin, room = int(self.offsets[index]), length - FRAMES - 1
            order = np.argsort(score[begin:begin + room])[:max(per, room // 10)]
            rows.append(begin + np.sort(order)[np.linspace(0, len(order) - 1, per).round().astype(int)])
        self.closed_start = torch.as_tensor(np.stack(rows), device=self.device).long()

    def batch(self, size: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        recording = torch.multinomial(self.probability, size, replacement=True, generator=generator)
        self.last_recording = recording
        length = self.lengths[recording]
        draw = torch.rand(size, 2, device=self.device, generator=generator)
        start = 1 + (draw[:, 0] * (length - FRAMES)).long().clamp(max=length - FRAMES - 1)
        canonical = (draw[:, 1] * length).long().clamp(max=length - 1)
        return self.cut(recording, start, canonical)

    def fixed(self, per_recording: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evenly spaced evaluation clips; the reference face shape is taken from the recording's first frame."""
        recording, start = [], []
        for index, length in enumerate(self.lengths.tolist()):
            for value in np.linspace(1, length - FRAMES - 1, per_recording).round().astype(int):
                recording.append(index)
                start.append(int(value))
        recording = torch.tensor(recording, device=self.device)
        return recording, torch.tensor(start, device=self.device), torch.zeros_like(recording)


def build_ditto(upstream: str, weights: str, device: torch.device):
    sys.path.insert(0, upstream)
    from MotionDiT.src.models.modules.adan import Adan
    from MotionDiT.src.models.modules.diffusion import MotionDiffusion
    from MotionDiT.src.models.modules.model import MotionDecoder

    decoder = MotionDecoder(nfeats=265, seq_len=FRAMES, latent_dim=512, ff_size=1024, num_layers=8, num_heads=8,
                            dropout=0.1, cond_feature_dim=1103)
    optimizer_state = None
    if weights:  # empty = random start (training from scratch)
        state = torch.load(weights, map_location="cpu", weights_only=False)
        if "model" in state:
            optimizer_state = state.get("optimizer")
            state = state["model"]
        elif "model_state_dict" in state:
            state = state["model_state_dict"]
        decoder.load_state_dict(state)
    diffusion = MotionDiffusion(decoder, horizon=FRAMES, repr_dim=265, n_timestep=1000, schedule="cosine", loss_type="l2",
                                clip_denoised=False, predict_epsilon=False, guidance_weight=2, use_p2=False,
                                cond_drop_prob=0.2, use_last_frame_loss=True, use_reg_loss=False).to(device)
    optimizer = Adan(decoder.parameters(), lr=1e-4, betas=(0.02, 0.08, 0.01), eps=1e-8, weight_decay=0.02)
    return decoder, diffusion, optimizer, optimizer_state


def motion_loss(prediction: torch.Tensor, target: torch.Tensor, preceding: torch.Tensor,
                continuous: torch.Tensor | None = None, first_weight: float = 1.0) -> torch.Tensor:
    """continuous [B] bool: samples whose reference frame is the frame just before the window (the first predicted
    frame must then match it); samples given a closed-mouth reference frame from elsewhere get no such term.
    first_weight scales that first-frame term (1 = the original recipe)."""
    total = prediction.new_zeros(())
    for start, end in PARTS:
        p, t = prediction[..., start:end], target[..., start:end]
        pv, tv = p[:, 1:] - p[:, :-1], t[:, 1:] - t[:, :-1]
        total = total + F.mse_loss(p, t) + F.mse_loss(pv, tv) + F.mse_loss(pv[:, 1:] - pv[:, :-1], tv[:, 1:] - tv[:, :-1])
        if continuous is None:
            total = total + first_weight * F.mse_loss(p[:, 0], preceding[..., start:end])
        else:
            gap = (p[:, 0] - preceding[..., start:end]).pow(2).mean(dim=-1)
            total = total + first_weight * (gap * continuous).sum() / continuous.sum().clamp_min(1)
    return total


class SyncJudge:
    """Scores 16-frame motion windows of a clip against every 16-frame audio window of the same clip."""

    def __init__(self, checkpoints: list[str], device: torch.device) -> None:
        self.models = []
        for path in checkpoints:
            model, kind = load_model(path, device)
            if kind != "full":
                raise SystemExit(f"{path} does not read all 265 motion values")
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            self.models.append(model)
        self.device = device
        self.places = torch.arange(FRAMES - WINDOW + 1, device=device)
        self.window = torch.arange(WINDOW, device=device)

    def scores(self, motion: torch.Tensor, audio: torch.Tensor, starts: torch.Tensor,
               reference: torch.Tensor | None = None) -> list[torch.Tensor]:
        """motion [B, 80, 265] as Ditto holds it (scale minus one), audio [B, 80, 1024], starts [B, K].
        Returns, per sync model, cosine scores [B, K, 65] of each motion window against all audio windows.
        With reference (recorded motion of the same clips, no gradient) the result is a list of pairs: those scores and
        [B, K] scores of the reference's windows against the audio at the same place."""
        raw = motion.clone()
        raw[..., 0] = raw[..., 0] + 1.0
        batch, picks = starts.shape
        rows = starts[:, :, None] + self.window
        windows = raw[torch.arange(batch, device=self.device)[:, None, None], rows].flatten(0, 1)
        with torch.no_grad():
            sound = audio[:, self.places[:, None] + self.window].flatten(0, 1)
        out = []
        for model in self.models:
            with torch.no_grad():
                heard = torch.cat([model.embed_audio(part) for part in sound.split(8192)]).view(batch, len(self.places), -1)
            seen = model.embed_motion(windows).view(batch, picks, -1)
            score = torch.einsum("bkd,bpd->bkp", seen, heard)
            if reference is None:
                out.append(score)
                continue
            with torch.no_grad():
                real = reference.clone()
                real[..., 0] = real[..., 0] + 1.0
                real = model.embed_motion(real[torch.arange(batch, device=self.device)[:, None, None], rows].flatten(0, 1)).view(batch, picks, -1)
                right = heard[torch.arange(batch, device=self.device)[:, None], starts]
            out.append((score, (real * right).sum(dim=-1)))
        return out

    def loss(self, motion: torch.Tensor, audio: torch.Tensor, weight: torch.Tensor, picks: int,
             generator: torch.Generator, reference: torch.Tensor | None = None, content_weight: float = 0.0):
        """Cross-entropy of "the audio at the same place" against all places more than one frame away.
        With reference and content_weight > 0 (2026-12-07): plus content_weight x a penalty whenever the predicted window
        scores below the RECORDED window of the same clip against the same in-time audio (hinge on the scaled score
        difference; zero once the prediction scores as high as the recording). The cross-entropy alone only asks "does
        this mouth fit its own moment better than other moments", which a mouth of the wrong size or without lip
        closures can satisfy; this term asks AnimSyncNet v2's other question. Returns then (loss, correct, stats)."""
        batch = len(motion)
        starts = torch.randint(0, FRAMES - WINDOW + 1, (batch, picks), device=self.device, generator=generator)
        distance = (self.places[None, None, :] - starts[:, :, None]).abs()
        total = motion.new_zeros(())
        correct = 0.0
        use_content = reference is not None and content_weight > 0
        below = gap = 0.0
        for model, score in zip(self.models, self.scores(motion, audio, starts, reference if use_content else None)):
            if use_content:
                score, real = score
            logits = (score * model.logit_scale.exp()).masked_fill(distance == 1, float("-inf"))
            each = F.cross_entropy(logits.flatten(0, 1), starts.flatten(), reduction="none").view(batch, picks).mean(dim=1)
            if use_content:
                own = torch.gather(score, 2, starts[:, :, None])[..., 0]
                short = (real - own) * model.logit_scale.exp()
                each = each + content_weight * F.relu(short).mean(dim=1)
                below += float(((short > 0).float().mean(dim=1) * weight).sum() / weight.sum().clamp_min(1e-6))
                gap += float((F.relu(short).mean(dim=1) * weight).sum() / weight.sum().clamp_min(1e-6))
            total = total + (each * weight).sum() / weight.sum().clamp_min(1e-6)
            correct += float(((logits.argmax(dim=-1) == starts).float().mean(dim=1) * weight).sum() / weight.sum().clamp_min(1e-6))
        if use_content:
            return total / len(self.models), correct / len(self.models), {"below_recorded": below / len(self.models), "content_penalty": gap / len(self.models)}
        return total / len(self.models), correct / len(self.models)

    @torch.no_grad()
    def measure_starts(self, count: int) -> torch.Tensor:
        return torch.arange(15, FRAMES - WINDOW - 15 + 1, 4, device=self.device)[None].expand(count, -1)

    @torch.no_grad()
    def measure(self, motion: torch.Tensor, audio: torch.Tensor, speaking: torch.Tensor | None = None,
                groups: torch.Tensor | None = None) -> dict:
        """Per motion window (every 4th place with 15 free frames on both sides): share of the 30 shifted audio
        windows (1..15 frames early or late) that score below the audio at the right place; averaged over models'
        mean score. Also how often the best-scoring place is within one frame.
        speaking [B, K] marks the windows in which the recorded mouth moves (the rest is mostly silence);
        groups [B] gives a recording index per clip, for per-recording means."""
        starts = self.measure_starts(len(motion))
        score = torch.cat([torch.stack(self.scores(motion[part], audio[part], starts[part])).mean(dim=0)
                           for part in torch.arange(len(motion), device=self.device).split(128)])
        shifts = torch.arange(-15, 16, device=self.device)
        taken = torch.gather(score, 2, (starts[:, :, None] + shifts).clamp(0, len(self.places) - 1))
        right = taken[:, :, 15:16]
        wins = (right > taken).float()
        lag = shifts.abs()
        best = taken.argmax(dim=-1) - 15
        rank = wins[..., lag > 0].mean(dim=-1)
        near = (best.abs() <= 1).float()
        out = {"rank_all": float(rank.mean()), "rank_fine": float(wins[..., (lag > 0) & (lag <= 3)].mean()),
               "rank_mid": float(wins[..., (lag >= 4) & (lag <= 7)].mean()), "rank_coarse": float(wins[..., lag >= 8].mean()),
               "within_1": float(near.mean()), "exact": float((best == 0).float().mean()),
               "score_right": float(right.mean())}
        if speaking is not None:
            out["speaking"] = {"rank_all": float(rank[speaking].mean()), "rank_fine": float(wins[..., (lag > 0) & (lag <= 3)].mean(dim=-1)[speaking].mean()),
                               "within_1": float(near[speaking].mean()), "exact": float((best == 0).float()[speaking].mean())}
        if groups is not None:
            keep = speaking.float() if speaking is not None else torch.ones_like(rank)
            count = torch.zeros(int(groups.max()) + 1, device=self.device).index_add_(0, groups, keep.sum(dim=1))
            total = torch.zeros_like(count).index_add_(0, groups, (rank * keep).sum(dim=1))
            hit = torch.zeros_like(count).index_add_(0, groups, (near * keep).sum(dim=1))
            out["by_recording"] = {"windows": count.tolist(), "rank_all": (total / count.clamp_min(1)).tolist(),
                                   "within_1": (hit / count.clamp_min(1)).tolist()}
        return out


@torch.no_grad()
def generate(diffusion, preceding: torch.Tensor, conditioning: torch.Tensor, seed: int, chunk: int = 256) -> torch.Tensor:
    """Ditto's own sampler (50 steps, guidance 2) on fixed noise."""
    generator = torch.Generator(device=conditioning.device)
    generator.manual_seed(seed)
    noise = torch.randn((len(conditioning), FRAMES, 265), device=conditioning.device, generator=generator)
    state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    torch.manual_seed(seed)  # the sampler draws its step noise from the global generator
    out = []
    for begin in range(0, len(conditioning), chunk):
        part = slice(begin, begin + chunk)
        out.append(diffusion.ddim_sample((len(conditioning[part]), FRAMES, 265), preceding[part], conditioning[part], noise=noise[part]))
    torch.random.set_rng_state(state)
    if cuda_state is not None:
        torch.cuda.set_rng_state_all(cuda_state)
    return torch.cat(out)


@torch.no_grad()
def evaluate(diffusion, clips: Clips, judges: dict[str, SyncJudge], per_recording: int, seed: int) -> dict:
    diffusion.eval()
    recording, start, canonical = clips.fixed(per_recording)
    motion, preceding, conditioning = clips.cut(recording, start, canonical)
    made = generate(diffusion, preceding, conditioning, seed)
    audio = conditioning[..., :1024]
    # "Speaking" windows: the recorded expression values move more than in the median window of this set.
    first = next(iter(judges.values())) if judges else None
    speaking = None
    if first is not None:
        rows = first.measure_starts(len(motion))[:, :, None] + first.window
        seen = motion[torch.arange(len(motion), device=motion.device)[:, None, None], rows][..., EXPRESSION:]
        movement = (seen[:, :, 1:] - seen[:, :, :-1]).abs().mean(dim=(-1, -2))
        speaking = movement > movement.median()
    report = {"clips": len(motion), "recordings": clips.names,
              "expression_error": float(F.mse_loss(made[..., EXPRESSION:], motion[..., EXPRESSION:])),
              "pose_error": float(F.mse_loss(made[..., 1:EXPRESSION], motion[..., 1:EXPRESSION])),
              "expression_movement": float((made[:, 1:, EXPRESSION:] - made[:, :-1, EXPRESSION:]).abs().mean()),
              "expression_movement_recorded": float((motion[:, 1:, EXPRESSION:] - motion[:, :-1, EXPRESSION:]).abs().mean())}
    for name, judge in judges.items():
        report[name] = {"generated": judge.measure(made, audio, speaking, recording),
                        "recorded": judge.measure(motion, audio, speaking, recording)}
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--upstream", default="ditto/upstream_train")
    parser.add_argument("--weights", default="", help="MotionDiT weights to start from; empty = random start (from scratch)")
    parser.add_argument("--english", default="ditto/features/full/production")
    parser.add_argument("--english-datasets", default="hdtf,voxceleb2")
    parser.add_argument("--korean", default="", help="Korean feature root with train/aihub538 (motion and audio)")
    parser.add_argument("--korean-eval", default="", help="Korean feature root with dev/aihub538 and test/aihub538")
    parser.add_argument("--korean-cond", default="", help="parallel tree with emotion/eye files for Korean")
    parser.add_argument("--extra", nargs="*", default=[], help="further data as <root>=<dataset> in the same folder layout "
                        "(its train split is trained on, a sample of its val split is evaluated), e.g. /data/ta2-pack=ta2")
    parser.add_argument("--korean-share", type=float, default=0.5)
    parser.add_argument("--shares", default="", help="fixed draw shares per dataset, e.g. aihub538=0.35,ta2=0.35 (overrides --korean-share)")
    parser.add_argument("--eval-splits", default="dev")
    parser.add_argument("--sync", nargs="*", default=[], help="sync models used as the loss")
    parser.add_argument("--judge", nargs="*", default=[], help="other sync models, used only to measure")
    parser.add_argument("--sync-weight", type=float, default=0.0)
    parser.add_argument("--content-weight", type=float, default=0.0,
                        help="inside the sync loss: weight of the penalty for scoring below the recorded motion of the same clip "
                             "against the same in-time audio (0 = the loss as before 2026-12-07)")
    parser.add_argument("--sync-picks", type=int, default=4, help="motion windows per clip in the sync loss")
    parser.add_argument("--sync-clips", type=int, default=128, help="clips per batch that get the sync loss")
    parser.add_argument("--sync-grad", default="expression", choices=("expression", "all"),
                        help="which predicted values the sync loss may change")
    parser.add_argument("--steps", type=int, default=0, help="0 = only evaluate the starting weights")
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--accumulate", type=int, default=1, help="batches per optimizer update (effective batch = batch x this)")
    parser.add_argument("--amp", action="store_true", help="bf16 mixed precision in the decoder, as in the original run")
    parser.add_argument("--movement-weight", type=float, default=0.0,
                        help="weight of a term that keeps the predicted expression movement at the recorded size "
                             "(squared log ratio of mean frame-to-frame change, per clip)")
    parser.add_argument("--sync-start", type=int, default=0, help="updates before the sync loss is switched on")
    parser.add_argument("--sync-ramp", type=int, default=0, help="updates over which the sync weight then rises to its value")
    parser.add_argument("--keep-every", type=int, default=0, help="also keep a copy of the weights every N updates")
    parser.add_argument("--resume", default="", help="latest.pt of an interrupted run of the same settings; continues after its step")
    parser.add_argument("--fresh-optimizer", action="store_true")
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--eval-per-recording", type=int, default=8)
    parser.add_argument("--train-cap", type=int, default=0, help="use only the first N recordings per dataset (smoke test)")
    parser.add_argument("--closed-ref", type=float, default=0.0,
                        help="share of training clips whose reference frame (the model's motion condition) is a closed-mouth "
                             "frame of the same recording instead of the frame just before the window, as at inference where "
                             "the reference is the (closed-mouth) source picture; those clips get no first-frame continuity term")
    parser.add_argument("--closed-readout", default="", help="npz with the lip-point opening readout (dims, mean, scale, weights)")
    parser.add_argument("--first-frame-weight", type=float, default=1.0,
                        help="weight of the term that makes the first predicted frame match the reference frame (1 = original)")
    parser.add_argument("--closed-start", type=float, default=0.0,
                        help="share of windows that start right after one of the recording's most closed-mouth frames, so the "
                             "reference is a real closed frame followed by real motion (as when a closed source picture starts the "
                             "video); needs --closed-readout. The other windows stay those of a run without it.")
    parser.add_argument("--seed", type=int, default=1701)
    args = parser.parse_args()

    os.environ.setdefault("TQDM_DISABLE", "1")
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "log.jsonl")

    def log(record: dict) -> None:
        record["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

    decoder, diffusion, optimizer, optimizer_state = build_ditto(args.upstream, args.weights, device)
    for group in optimizer.param_groups:
        group["lr"] = args.lr
    if optimizer_state is not None and not args.fresh_optimizer:
        optimizer.load_state_dict(optimizer_state)
        for group in optimizer.param_groups:
            group["lr"] = args.lr
    judges = {}
    if args.sync:
        judges["loss_models"] = SyncJudge(args.sync, device)
    if args.judge:
        judges["other_models"] = SyncJudge(args.judge, device)
    eval_sets = {}
    for split in [name for name in args.eval_splits.split(",") if name]:
        eval_sets[f"korean_{split}"] = Clips(folders(args.korean_eval, split, "aihub538"), device, args.korean_cond, split)
    english_val = [item for name in args.english_datasets.split(",") for item in folders(args.english, "val", name)]
    if english_val:
        eval_sets["english_val"] = Clips(english_val[::max(1, len(english_val) // 60)], device)
    extra = [item.rsplit("=", 1) for item in args.extra]
    for root, name in extra:
        held_out = folders(root, "val", name)
        if held_out:
            eval_sets[f"{name}_val"] = Clips(held_out[::max(1, len(held_out) // 120)], device)

    def run_eval(step: int) -> None:
        report = {name: evaluate(diffusion, clips, judges, args.eval_per_recording, args.seed) for name, clips in eval_sets.items()}
        log({"event": "eval", "step": step, "report": report})

    log({"event": "start", "args": vars(args), "parameters": sum(p.numel() for p in decoder.parameters()),
         "optimizer_state_loaded": optimizer_state is not None and not args.fresh_optimizer,
         "eval": {name: {"recordings": len(clips.names), "hours": clips.hours()} for name, clips in eval_sets.items()}})
    if args.weights:
        run_eval(0)
    if not args.steps:
        return

    items = []
    for name in args.english_datasets.split(","):
        found = folders(args.english, "train", name)
        items += found[:args.train_cap] if args.train_cap else found
    if args.korean:
        found = folders(args.korean, "train", "aihub538")
        items += found[:args.train_cap] if args.train_cap else found
    for root, name in extra:
        found = folders(root, "train", name)
        items += found[:args.train_cap] if args.train_cap else found
    train = Clips(items, device, args.korean_cond, "train")
    # A share of 0 or less leaves Korean at its natural part (by amount of data).
    if args.shares:
        share = train.set_shares({k: float(v) for k, v in (item.split("=") for item in args.shares.split(","))})
    else:
        share = train.set_share(args.korean_share if args.korean and args.korean_share > 0 else None)
    log({"event": "data", "recordings": len(train.names), "hours": train.hours(), "share_of_draws": share})
    closed_generator = None
    if args.closed_ref > 0:
        if not args.closed_readout:
            raise SystemExit("--closed-ref needs --closed-readout")
        train.find_closed(args.closed_readout)
        closed_generator = torch.Generator(device=device)  # own stream: the batches stay those of a run without it
        closed_generator.manual_seed(args.seed + 2)
        log({"event": "closed_ref", "share": args.closed_ref, "frames_per_recording": int(train.closed.shape[1])})
    start_generator = None
    if args.closed_start > 0:
        if not args.closed_readout:
            raise SystemExit("--closed-start needs --closed-readout")
        train.find_closed_starts(args.closed_readout)
        start_generator = torch.Generator(device=device)  # own stream: the other windows stay those of a run without it
        start_generator.manual_seed(args.seed + 3)
        log({"event": "closed_start", "share": args.closed_start, "frames_per_recording": int(train.closed_start.shape[1])})

    first_step = 1
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=False)
        decoder.load_state_dict(saved["model_state_dict"])
        optimizer.load_state_dict(saved["optimizer"])
        first_step = saved["step"] + 1
        log({"event": "resume", "from_step": saved["step"]})
        del saved
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed + 7919 * (first_step - 1))  # a resumed run draws fresh batches from its step on
    # The sync loss draws from its own generator, so both arms of a comparison see the same batches and noise.
    sync_generator = torch.Generator(device=device)
    sync_generator.manual_seed(args.seed + 1 + 7919 * (first_step - 1))
    signal = diffusion.alphas_cumprod.to(device)
    sync = judges.get("loss_models") if args.sync_weight > 0 else None
    running: dict[str, list[float]] = {}
    started = time.time()

    def sync_weight_at(step: int) -> float:
        if sync is None or step <= args.sync_start:
            return 0.0
        if args.sync_ramp <= 0:
            return args.sync_weight
        return args.sync_weight * min(1.0, (step - args.sync_start) / args.sync_ramp)

    for step in range(first_step, args.steps + 1):
        diffusion.train()
        optimizer.zero_grad(set_to_none=True)
        weight_now = sync_weight_at(step)
        stats: dict[str, list[float]] = {}
        for micro in range(args.accumulate):
            motion, preceding, conditioning = train.batch(args.batch, generator)
            if start_generator is not None:
                move = torch.rand(args.batch, device=device, generator=start_generator) < args.closed_start
                pick = torch.randint(0, train.closed_start.shape[1], (args.batch,), device=device, generator=start_generator)
                draw = torch.rand(args.batch, device=device, generator=start_generator)
                if bool(move.any()):
                    chosen = train.last_recording[move]
                    local = train.closed_start[chosen, pick[move]] - train.offsets[chosen] + 1
                    canonical = (draw[move] * train.lengths[chosen]).long().clamp(max=train.lengths[chosen] - 1)
                    moved = train.cut(chosen, local, canonical)
                    motion, preceding, conditioning = motion.clone(), preceding.clone(), conditioning.clone()
                    motion[move], preceding[move], conditioning[move] = moved
            continuous = None
            if closed_generator is not None:
                swap = torch.rand(args.batch, device=device, generator=closed_generator) < args.closed_ref
                pick = torch.randint(0, train.closed.shape[1], (args.batch,), device=device, generator=closed_generator)
                reference = train.motion[train.closed[train.last_recording, pick]][..., :265].clone()
                reference[..., 0] -= 1.0
                preceding = torch.where(swap[:, None], reference, preceding)
                continuous = (~swap).float()
            timesteps = torch.randint(0, 1000, (args.batch,), device=device, generator=generator)
            noise = torch.randn(motion.shape, device=device, generator=generator)
            dropped = torch.rand(args.batch, device=device, generator=generator) < 0.2
            noisy = diffusion.q_sample(motion, timesteps, noise)
            # The decoder draws its own "drop the audio" choice; calling it once per group makes the choice known here.
            prediction = torch.empty_like(motion)
            kept = ~dropped
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
                seen = decoder(noisy[kept], preceding[kept], conditioning[kept], timesteps[kept], cond_drop_prob=0.0)
                unseen = (decoder(noisy[dropped], preceding[dropped], conditioning[dropped], timesteps[dropped], cond_drop_prob=1.0)
                          if bool(dropped.any()) else None)
            prediction[kept] = seen.float()
            if unseen is not None:
                prediction[dropped] = unseen.float()
            base = motion_loss(prediction, motion, preceding, continuous, args.first_frame_weight)
            loss = base
            stats.setdefault("motion_loss", []).append(float(base))
            if args.movement_weight > 0:
                made_move = (prediction[kept, 1:, EXPRESSION:] - prediction[kept, :-1, EXPRESSION:]).abs().mean(dim=(1, 2))
                real_move = (motion[kept, 1:, EXPRESSION:] - motion[kept, :-1, EXPRESSION:]).abs().mean(dim=(1, 2))
                ratio = torch.log((made_move + 1e-6) / (real_move + 1e-6))
                movement = (ratio ** 2 * signal[timesteps[kept]]).sum() / signal[timesteps[kept]].sum().clamp_min(1e-6)
                loss = loss + args.movement_weight * movement
                stats.setdefault("movement_loss", []).append(float(movement))
                stats.setdefault("movement_ratio", []).append(float(ratio.exp().mean()))
            if weight_now > 0:
                judged = prediction
                if args.sync_grad == "expression":
                    judged = torch.cat([prediction[..., :EXPRESSION].detach(), prediction[..., EXPRESSION:]], dim=-1)
                # Only clips whose audio the decoder saw; a subset keeps the cost of the audio side down.
                chosen = kept.nonzero().flatten()[:args.sync_clips]
                if args.content_weight > 0:
                    # the recorded expression values under the SAME (predicted) head values, so that only the mouth differs
                    recorded_mouth = torch.cat([prediction[chosen][..., :EXPRESSION].detach(), motion[chosen][..., EXPRESSION:]], dim=-1)
                    sync_loss, correct, content_stats = sync.loss(judged[chosen], conditioning[chosen, :, :1024], signal[timesteps[chosen]],
                                                                  args.sync_picks, sync_generator, recorded_mouth, args.content_weight)
                    for key, value in content_stats.items():
                        stats.setdefault(key, []).append(value)
                else:
                    sync_loss, correct = sync.loss(judged[chosen], conditioning[chosen, :, :1024], signal[timesteps[chosen]],
                                                   args.sync_picks, sync_generator)
                loss = loss + weight_now * sync_loss
                stats.setdefault("sync_loss", []).append(float(sync_loss))
                stats.setdefault("sync_correct", []).append(correct)
                if micro == 0 and step % 100 == 1:
                    # How hard each loss pulls on the predicted expression values (before weighting).
                    pull_motion, pull_sync = (torch.autograd.grad(value, prediction, retain_graph=True)[0][..., EXPRESSION:].norm()
                                              for value in (base, sync_loss))
                    log({"event": "pull", "step": step, "motion": float(pull_motion), "sync": float(pull_sync),
                         "sync_weight": weight_now})
            if not torch.isfinite(loss):
                raise SystemExit(f"non-finite loss at step {step}")
            (loss / args.accumulate).backward()
        optimizer.step()
        for key, values in stats.items():
            running.setdefault(key, []).append(sum(values) / len(values))
        if step % 100 == 0:
            log({"event": "train", "step": step, "steps_per_s": (step - first_step + 1) / (time.time() - started), "sync_weight": weight_now,
                 **{key: sum(values) / len(values) for key, values in running.items()}})
            running = {}
        if args.keep_every and step % args.keep_every == 0:
            torch.save({"model_state_dict": decoder.state_dict(), "step": step, "args": vars(args)}, os.path.join(args.out, f"step-{step}.pt"))
        if step % args.eval_every == 0 or step == args.steps:
            run_eval(step)
            torch.save({"model_state_dict": decoder.state_dict(), "optimizer": optimizer.state_dict(), "step": step, "args": vars(args)},
                       os.path.join(args.out, "latest.writing.pt"))
            os.replace(os.path.join(args.out, "latest.writing.pt"), os.path.join(args.out, "latest.pt"))
    log({"event": "done", "minutes": (time.time() - started) / 60})


if __name__ == "__main__":
    main()
