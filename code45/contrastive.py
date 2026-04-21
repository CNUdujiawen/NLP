from __future__ import annotations

from contextlib import nullcontext

import torch
import torch.nn.functional as F


def info_nce(z1: torch.Tensor, z2: torch.Tensor, tau: float = 0.07) -> torch.Tensor:
    """SimCLR-style InfoNCE using cosine similarity.

    AMP-safe: if outer training loop uses autocast(fp16), we disable autocast
    inside this function so logits stay float32 (prevents fp16 overflow when
    masking self-similarity).

    Args:
        z1, z2: [N, D] projected representations.
        tau: temperature.
    """
    assert z1.shape == z2.shape
    N = z1.shape[0]

    # If we're on CUDA, explicitly turn off autocast for numerically safe logits.
    ctx = torch.amp.autocast('cuda', enabled=False) if z1.is_cuda else nullcontext()
    with ctx:
        z1 = F.normalize(z1.float(), dim=1)
        z2 = F.normalize(z2.float(), dim=1)

        z = torch.cat([z1, z2], dim=0)  # [2N, D]
        sim = (z @ z.T) / tau           # float32 logits

        mask = torch.eye(2 * N, device=z.device, dtype=torch.bool)
        sim = sim.masked_fill(mask, torch.finfo(sim.dtype).min)

        pos = torch.arange(2 * N, device=z.device)
        pos = (pos + N) % (2 * N)

        return F.cross_entropy(sim, pos)
