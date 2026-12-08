from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .data import WINDOW


class ResidualBlock(nn.Module):
    def __init__(self, width: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(8, width)
        self.conv1 = nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation)
        self.conv2 = nn.Conv1d(width, width, 3, padding=1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv1(F.gelu(self.norm(x)))
        y = self.conv2(self.drop(F.gelu(y)))
        return x + y


class WindowEncoder(nn.Module):
    """[N, WINDOW, in_dim] -> unit-length embedding [N, out_dim]. Frame order is kept until the last layer."""

    def __init__(self, in_dim: int, width: int, depth: int, out_dim: int, dropout: float, frames: int = WINDOW) -> None:
        super().__init__()
        self.stem = nn.Linear(in_dim, width)
        self.blocks = nn.ModuleList(ResidualBlock(width, 1 + (i % 2), dropout) for i in range(depth))
        self.squeeze = nn.Conv1d(width, 64, 1)
        self.head = nn.Sequential(nn.Linear(64 * frames, 512), nn.GELU(), nn.Linear(512, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x).transpose(1, 2)
        for block in self.blocks:
            h = block(h)
        h = self.squeeze(F.gelu(h)).flatten(1)
        return F.normalize(self.head(h), dim=-1)


class MotionSyncNet(nn.Module):
    """Sync score between 16 frames of expression motion and the matching 16 frames of HuBERT audio."""

    architecture_id = "motion_syncnet_v1"

    def __init__(
        self,
        exp_mean: torch.Tensor,
        exp_std: torch.Tensor,
        width: int = 256,
        depth: int = 4,
        embed: int = 256,
        dropout: float = 0.1,
        short: int = 0,
    ) -> None:
        super().__init__()
        self.config = {"width": width, "depth": depth, "embed": embed, "dropout": dropout}
        # AnimSyncNet v2 (2026-12-07): besides the whole 16-frame window, three overlapping pieces of `short` frames are
        # embedded on their own, so that events of 2-3 frames (lips closing) are not averaged away. The returned
        # embedding is the concatenation scaled to unit length: a dot product of two of them is the mean of the cosines.
        self.short = short
        self.short_starts: tuple[int, ...] = ()
        if short:
            self.config["short"] = short
            self.architecture_id = "motion_syncnet_v2"
            self.short_starts = tuple(range(0, WINDOW - short + 1, max(1, (WINDOW - short) // 2)))
        self.register_buffer("exp_mean", exp_mean.clone())
        # Keypoint axes that never move in the data would otherwise be divided by ~0.
        floor = 0.05 * exp_std.median()
        self.register_buffer("exp_scale", 1.0 / exp_std.clamp_min(floor))
        self.register_buffer("exp_active", (exp_std > 1e-6).float())
        dims = exp_mean.numel()
        self.motion_encoder = WindowEncoder(2 * dims, width, depth, embed, dropout)
        self.audio_norm = nn.LayerNorm(1024)
        self.audio_encoder = WindowEncoder(1024, width, depth, embed, dropout)
        if short:
            self.motion_short = WindowEncoder(2 * dims, width, max(2, depth // 2), embed, dropout, frames=short)
            self.audio_short = WindowEncoder(1024, width, max(2, depth // 2), embed, dropout, frames=short)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))

    def embed_motion(self, exp: torch.Tensor) -> torch.Tensor:
        """exp: [N, WINDOW, 63] raw expression values exactly as stored in / predicted for Ditto."""
        x = (exp - self.exp_mean) * self.exp_scale * self.exp_active
        velocity = F.pad(x[:, 1:] - x[:, :-1], (0, 0, 1, 0))
        features = torch.cat([x, velocity], dim=-1)
        whole = self.motion_encoder(features)
        if not self.short:
            return whole
        parts = [whole] + [self.motion_short(features[:, start:start + self.short]) for start in self.short_starts]
        return torch.cat(parts, dim=-1) / math.sqrt(len(parts))

    def embed_audio(self, hubert: torch.Tensor) -> torch.Tensor:
        """hubert: [N, WINDOW, 1024]."""
        heard = self.audio_norm(hubert)
        whole = self.audio_encoder(heard)
        if not self.short:
            return whole
        parts = [whole] + [self.audio_short(heard[:, start:start + self.short]) for start in self.short_starts]
        return torch.cat(parts, dim=-1) / math.sqrt(len(parts))

    def scale(self) -> torch.Tensor:
        return self.logit_scale.clamp(max=math.log(50.0)).exp()

    def forward(self, exp: torch.Tensor, hubert: torch.Tensor) -> torch.Tensor:
        """Cosine similarity in [-1, 1] for matching rows."""
        return (self.embed_motion(exp) * self.embed_audio(hubert)).sum(-1)


def ranking_loss(
    model: MotionSyncNet, motion: torch.Tensor, audio: torch.Tensor, batch_weight: float,
    shifts: torch.Tensor | None = None,
    content: torch.Tensor | None = None, content_mask: torch.Tensor | None = None, content_weight: float = 1.0,
    content_names: tuple[str, ...] = (),
) -> tuple[torch.Tensor, dict[str, float]]:
    """motion [B, T, 63]; audio [B, C, T, 1024] with column 0 the in-sync audio, the rest time-shifted.

    Two questions per motion window, both answered by cross-entropy:
      shift: among its own audio at several time shifts, which one is in sync?
      batch: among the in-sync audio of every window in the batch, which one is its own?
    `shifts` [B, C] are the candidates' shifts in frames; a 0 outside column 0 marks a candidate that
    could not be drawn (it is the in-sync audio again) and is left out.
    """
    batch, candidates = audio.shape[:2]
    motion_embedding = model.embed_motion(motion)
    audio_embedding = model.embed_audio(audio.flatten(0, 1)).view(batch, candidates, -1)
    scale = model.scale()
    shift_logits = scale * torch.einsum("bd,bcd->bc", motion_embedding, audio_embedding)
    if shifts is not None:
        missing = shifts == 0
        missing[:, 0] = False
        shift_logits = shift_logits.masked_fill(missing, float("-inf"))
    target = torch.zeros(batch, dtype=torch.long, device=motion.device)
    shift_loss = F.cross_entropy(shift_logits, target)
    batch_logits = scale * motion_embedding @ audio_embedding[:, 0].T
    index = torch.arange(batch, device=motion.device)
    batch_loss = 0.5 * (F.cross_entropy(batch_logits, index) + F.cross_entropy(batch_logits.T, index))
    loss = shift_loss + batch_weight * batch_loss
    extra: dict[str, float] = {}
    if content is not None:
        # Third question (v2): for the in-sync audio, which of several mouth movements AT THE RIGHT TIME is the real one?
        # content [B, K, T, D] holds altered versions of the same window (no lip closure, too large, too small, blurred,
        # generated); content_mask [B, K] is False where an alteration changed too little to be told apart.
        kinds = content.shape[1]
        altered = model.embed_motion(content.flatten(0, 1)).view(batch, kinds, -1)
        own = (motion_embedding * audio_embedding[:, 0]).sum(-1, keepdim=True)
        other = torch.einsum("bd,bkd->bk", audio_embedding[:, 0], altered)
        if content_mask is None:
            content_mask = torch.ones_like(other, dtype=torch.bool)
        # mask AFTER scaling: scale * (-inf) would give the temperature a NaN gradient
        content_logits = torch.cat([scale * own, (scale * other).masked_fill(~content_mask, float("-inf"))], dim=1)
        content_loss = F.cross_entropy(content_logits, target)
        loss = loss + content_weight * content_loss
        extra["content_loss"] = float(content_loss.detach())
        with torch.no_grad():
            wins = (own > other).float()
            for index in range(kinds):
                name = content_names[index] if index < len(content_names) else f"kind{index}"
                seen = content_mask[:, index]
                extra[f"real_above_{name}"] = float(wins[seen, index].mean()) if bool(seen.any()) else float("nan")
    with torch.no_grad():
        rank = (shift_logits[:, :1] > shift_logits[:, 1:]).float().mean()
    return loss, {
        "loss": float(loss),
        "shift_loss": float(shift_loss),
        "batch_loss": float(batch_loss),
        "train_rank": float(rank),
        "scale": float(scale),
        **extra,
    }
