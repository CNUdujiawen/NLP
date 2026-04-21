from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from code45.models.gcn import GCN


class ProjectionHead(nn.Module):
    def __init__(self, hidden: int = 768, proj: int = 256):
        super().__init__()
        self.fc1 = nn.Linear(hidden, hidden)
        self.fc2 = nn.Linear(hidden, proj)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class CoDEModel(nn.Module):
    def __init__(self, bert_name: str, num_labels: int = 3, dropout: float = 0.7, proj_dim: int = 256):
        super().__init__()
        self.bert = AutoModel.from_pretrained(bert_name)
        self.gcn = GCN(hidden_size=self.bert.config.hidden_size, dropout=dropout)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)
        self.proj = ProjectionHead(hidden=self.bert.config.hidden_size, proj=proj_dim)

    def forward(self, node_feats: torch.Tensor, adj_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.gcn(node_feats, adj_norm)
        doc = h[0]
        logits = self.classifier(doc)
        return doc, logits

    def project(self, doc_repr: torch.Tensor) -> torch.Tensor:
        z = self.proj(doc_repr)
        z = F.normalize(z, dim=-1)
        return z
