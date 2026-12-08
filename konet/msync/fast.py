"""Whole-corpus-on-device data path: batches are assembled by tensor indexing, no per-sample file reads."""
from __future__ import annotations

import os

import numpy as np
import torch

from .data import FAR, MAX_SHIFT, MID, NEAR, WINDOW, Corpus


class DeviceCorpus:
    def __init__(self, corpus: Corpus, device: torch.device, mass: dict[str, float] | None = None,
                 held_out: np.ndarray | None = None, near_one: bool = False, tolerance: int = 0) -> None:
        self.segments = corpus.segments
        self.device = device
        self.offsets = torch.from_numpy(corpus.offsets).to(device)
        self.valid = torch.from_numpy(corpus.valid).to(device)
        # MSYNC_HOST_DATA=1 keeps motion and audio in CPU memory and moves only each batch to the GPU, instead of
        # holding the whole training set on the GPU.
        self.store = torch.device("cpu") if os.environ.get("MSYNC_HOST_DATA") == "1" else device
        self.motion = torch.from_numpy(corpus.exp).to(self.store)
        total = int(corpus.offsets[-1])
        # Half precision only for storage; batches are converted back to float32.
        self.audio = torch.empty((total, 1024), dtype=torch.float16, device=self.store)
        for index in range(len(corpus.segments)):
            begin, end = int(corpus.offsets[index]), int(corpus.offsets[index + 1])
            # Read each file outright instead of through Corpus.audio(): that keeps a memory map
            # open per segment, which exceeds the open-file limit when every segment is touched.
            values = np.load(corpus.segments[index].audio_path)
            if values.shape != (end - begin, 1024):
                raise ValueError(f"unexpected audio shape {values.shape} in {corpus.segments[index].audio_path}")
            self.audio[begin:end] = torch.from_numpy(values).to(self.store)
        weight = self.valid.double().sqrt()
        if held_out is not None:
            # Held-out recordings stay in memory (one cache serves every fold) but are never drawn.
            weight[torch.from_numpy(held_out).to(device)] = 0
        if mass:
            # Fixed share of the training windows per dataset, e.g. half Korean and half English,
            # instead of whatever the segment counts happen to give.
            names = [segment.dataset for segment in corpus.segments]
            for name, share in mass.items():
                member = torch.tensor([n == name for n in names], device=device)
                if not bool(member.any()):
                    raise ValueError(f"no segments of dataset {name}")
                weight[member] *= share / weight[member].sum()
            listed = torch.tensor([n in mass for n in names], device=device)
            if not bool(listed.all()):
                raise ValueError("every dataset needs a share")
        self.probability = (weight / weight.sum()).float()
        self.frames = torch.arange(WINDOW, device=device)
        self.span = torch.arange(-MAX_SHIFT, WINDOW + MAX_SHIFT, device=device)
        # With accurately timed recordings a one-frame shift is a real negative too.
        near = np.array([-3, -2, -1, 1, 2, 3]) if near_one else NEAR
        self.pools = [torch.from_numpy(pool).to(device) for pool in (near, MID, FAR)]
        # "Tolerant" variant: the in-sync audio is taken up to `tolerance` frames early or late, and only
        # shifts of 4 frames or more count as wrong. Such a model keeps scoring high when a recording's
        # timing is slightly off, and is meant to be used together with the sharp models.
        self.tolerance = tolerance
        if tolerance:
            if tolerance > 2:
                raise ValueError("tolerance above 2 frames would overlap the wrong shifts")
            self.pools = self.pools[1:]

    def batch(self, size: int, generator: torch.Generator, per_group: int = 2, elsewhere: int = 0
              ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`elsewhere` adds that many audio windows from other places of the same recording (more than
        MAX_SHIFT frames away). Their entry in the returned shifts is 0 when no such place exists, and the
        loss leaves those out (see ranking_loss)."""
        segment = torch.multinomial(self.probability, size, replacement=True, generator=generator)
        fraction = torch.rand(size, device=self.device, generator=generator)
        start = MAX_SHIFT + (fraction * self.valid[segment]).long().clamp(max=self.valid[segment] - 1)
        base = self.offsets[segment] + start
        picks = []
        for pool in self.pools:
            order = torch.rand(size, len(pool), device=self.device, generator=generator).argsort(dim=1)
            picks.append(pool[order[:, :per_group]])
        if elsewhere:
            valid = self.valid[segment][:, None]
            other = MAX_SHIFT + (torch.rand(size, elsewhere, device=self.device, generator=generator) * valid).long().clamp(max=valid - 1)
            distance = other - start[:, None]
            picks.append(torch.where(distance.abs() > MAX_SHIFT, distance, torch.zeros_like(distance)))
        right = torch.zeros(size, 1, dtype=torch.long, device=self.device)
        if self.tolerance:
            right = torch.randint(-self.tolerance, self.tolerance + 1, (size, 1), device=self.device, generator=generator)
        candidates = torch.cat([right, *picks], dim=1)
        rows = (base[:, None] + self.frames).to(self.store)
        self.last_rows = rows  # corpus rows of the motion windows just drawn (train_v2.py looks up generated motion there)
        motion = self.motion[rows].to(self.device, non_blocking=True)
        audio = self.audio[((base[:, None] + candidates)[:, :, None] + self.frames).to(self.store)].to(self.device).float()
        return motion, audio, candidates

    def fetch(self, windows: list[tuple[int, int]]) -> tuple[torch.Tensor, torch.Tensor]:
        """For evaluation: motion [n, WINDOW, D] and audio spans [n, WINDOW + 2*MAX_SHIFT, 1024]."""
        segment = torch.tensor([index for index, _ in windows], device=self.device)
        start = torch.tensor([begin for _, begin in windows], device=self.device)
        base = self.offsets[segment] + start
        return (self.motion[(base[:, None] + self.frames).to(self.store)].to(self.device),
                self.audio[(base[:, None] + self.span).to(self.store)].to(self.device).float())


class HostCorpus:
    """Same interface, reading from RAM/memory maps on the CPU (slower path that needs little GPU memory)."""

    def __init__(self, corpus: Corpus, device: torch.device, seed: int) -> None:
        from .data import TrainSampler

        self.segments = corpus.segments
        self.corpus = corpus
        self.device = device
        self.sampler = TrainSampler(corpus, seed)

    def batch(self, size: int, generator: torch.Generator, per_group: int = 2, elsewhere: int = 0
              ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if elsewhere:
            raise ValueError("windows from elsewhere in the recording need --preload")
        motion, audio, candidates = self.sampler.batch(size)
        return (torch.from_numpy(motion).to(self.device), torch.from_numpy(audio).to(self.device),
                torch.from_numpy(candidates).to(self.device))

    def fetch(self, windows: list[tuple[int, int]]) -> tuple[torch.Tensor, torch.Tensor]:
        motion = np.stack([self.corpus.motion_window(i, s) for i, s in windows])
        spans = np.stack([self.corpus.audio_span(i, s) for i, s in windows])
        return torch.from_numpy(motion).to(self.device), torch.from_numpy(spans).to(self.device)
