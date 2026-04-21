from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphConvolution(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.bias = None
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        h = x @ self.weight
        out = adj_norm @ h
        if self.bias is not None:
            out = out + self.bias
        return out


class GCN(nn.Module):
    def __init__(self, hidden_size: int, dropout: float = 0.7):
        super().__init__()
        self.gc1 = GraphConvolution(hidden_size, hidden_size)
        self.gc2 = GraphConvolution(hidden_size, hidden_size)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.gc1(x, adj_norm))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.gc2(x, adj_norm)
        return x
