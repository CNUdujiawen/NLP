from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class PCAStats:
    eigvec: torch.Tensor  # [D, D]
    eigval: torch.Tensor  # [D]


def compute_pca(x: torch.Tensor) -> PCAStats:
    x = x.float()
    x = x - x.mean(dim=0, keepdim=True)
    cov = (x.T @ x) / max(x.shape[0] - 1, 1)
    eigval, eigvec = torch.linalg.eigh(cov)  # ascending
    idx = torch.argsort(eigval, descending=True)
    eigval = eigval[idx]
    eigvec = eigvec[:, idx]
    return PCAStats(eigvec=eigvec, eigval=eigval)


def apply_pca_jitter(emb: torch.Tensor, pca: PCAStats, sigma: float = 0.1) -> torch.Tensor:
    if sigma <= 0:
        return emb

    device = emb.device

    # ✅ 关键：把 PCA 统计量放到与 emb 相同的 device 上（只搬一次，并缓存）
    if pca.eigvec.device != device:
        pca.eigvec = pca.eigvec.to(device=device, dtype=torch.float32)
        pca.eigval = pca.eigval.to(device=device, dtype=torch.float32)

    emb_f = emb.float()
    D = emb_f.shape[0]

    alpha = torch.normal(mean=0.0, std=sigma, size=(D,), device=device, dtype=torch.float32)
    delta = pca.eigvec @ (alpha * pca.eigval)

    # 保持原 dtype（fp16 训练时返回 fp16）
    return (emb_f + delta).to(dtype=emb.dtype)
