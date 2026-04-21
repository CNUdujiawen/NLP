from __future__ import annotations

import torch
import torch.nn as nn


class GCNLayer(nn.Module):
    """A simple dense GCN layer using the normalized adjacency.

    Implements:
        H^{l+1} = sigma( D^{-1/2} (A+I) D^{-1/2} H^l W^l )

    Notes:
    - This implementation is intentionally simple and transparent.
    - For our graphs (<= a few hundred nodes), dense adjacency is acceptable.
    """

    def __init__(self, in_dim: int, out_dim: int, activation: nn.Module | None = None, dropout: float = 0.0):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim, bias=True)
        self.activation = activation
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    @staticmethod
    def normalize_adj(adj: torch.Tensor) -> torch.Tensor:
        """Compute D^{-1/2} (A+I) D^{-1/2}.

        Args:
            adj: (N, N) dense adjacency with 0/1 entries, no self-loop required.
        """
        n = adj.size(0)
        device = adj.device
        adj_hat = adj + torch.eye(n, device=device, dtype=adj.dtype)
        deg = adj_hat.sum(dim=1)  # (N,)
        deg_inv_sqrt = torch.pow(deg.clamp(min=1e-12), -0.5)
        d_mat = torch.diag(deg_inv_sqrt)
        return d_mat @ adj_hat @ d_mat

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # x: (N, in_dim), adj: (N, N)
        norm_adj = self.normalize_adj(adj)
        h = norm_adj @ x
        h = self.lin(h)
        if self.activation is not None:
            h = self.activation(h)
        h = self.dropout(h)
        return h


class GCN(nn.Module):
    """Two-layer GCN, matching the paper's l=2 setting."""

    def __init__(self, hidden_dim: int = 768, dropout: float = 0.7):
        super().__init__()
        # Keep dimensionality 768 -> 768, as in the paper.
        self.gcn1 = GCNLayer(hidden_dim, hidden_dim, activation=nn.ReLU(), dropout=dropout)
        self.gcn2 = GCNLayer(hidden_dim, hidden_dim, activation=None, dropout=0.0)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        x = self.gcn1(x, adj)
        x = self.gcn2(x, adj)
        return x
