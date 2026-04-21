from __future__ import annotations

import torch


def apply_slm(input_ids: torch.Tensor, attention_mask: torch.Tensor, mask_token_id: int, ratio: float, special_token_ids: set[int]) -> torch.Tensor:
    """Sentence-Level Masking (SLM): mask a ratio of eligible tokens."""
    if ratio <= 0:
        return input_ids

    ids = input_ids.clone()
    eligible = attention_mask.bool()
    for tid in special_token_ids:
        eligible &= (ids != tid)

    for b in range(ids.size(0)):
        pos = torch.nonzero(eligible[b], as_tuple=False).view(-1)
        if pos.numel() == 0:
            continue
        k = max(1, int(pos.numel() * ratio))
        chosen = pos[torch.randperm(pos.numel(), device=pos.device)[:k]]
        ids[b, chosen] = mask_token_id

    return ids
