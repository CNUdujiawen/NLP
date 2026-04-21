from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

from src.data.graph_dataset import build_adj
from src.models.gcn import GCN


@dataclass
class EncodeConfig:
    bert_name: str
    doc_max_len: int = 512
    sent_max_len: int = 128
    event_max_len: int = 32


class CoDEGCNClassifier(nn.Module):
    """Graph classifier: BERT node init + 2-layer GCN + doc-node classification.

    This corresponds to the paper's graph learning module (without contrastive loss yet).
    """

    def __init__(
        self,
        encode_cfg: EncodeConfig,
        num_labels: int = 3,
        dropout: float = 0.7,
    ):
        super().__init__()
        self.encode_cfg = encode_cfg
        self.tokenizer = AutoTokenizer.from_pretrained(encode_cfg.bert_name)
        self.bert = AutoModel.from_pretrained(encode_cfg.bert_name)
        hidden = self.bert.config.hidden_size

        self.gcn = GCN(hidden_dim=hidden, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, num_labels)

    def _encode_texts(self, texts: List[str], max_len: int, device: torch.device) -> torch.Tensor:
        # Returns CLS embeddings: (B, hidden)
        if len(texts) == 0:
            return torch.empty((0, self.bert.config.hidden_size), device=device)
        enc = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        out = self.bert(**enc)
        cls = out.last_hidden_state[:, 0, :]
        return cls

    def forward(self, batch: Dict[str, Any]) -> torch.Tensor:
        """Return logits for each document in the batch."""
        device = next(self.parameters()).device

        doc_texts: List[str] = batch["doc_texts"]
        sentence_texts: List[List[str]] = batch["sentence_texts"]
        events: List[List[Tuple[str, int]]] = batch["events"]

        # ---- encode doc nodes ----
        doc_emb = self._encode_texts(doc_texts, self.encode_cfg.doc_max_len, device=device)  # (B, H)

        # ---- encode sentence nodes ----
        flat_sents: List[str] = []
        sent_counts: List[int] = []
        for s_list in sentence_texts:
            sent_counts.append(len(s_list))
            flat_sents.extend(s_list)
        sent_emb_all = self._encode_texts(flat_sents, self.encode_cfg.sent_max_len, device=device)  # (sumS, H)

        # ---- encode event nodes ----
        flat_events: List[str] = []
        ev_counts: List[int] = []
        for ev_list in events:
            ev_counts.append(len(ev_list))
            flat_events.extend([t for (t, _) in ev_list])
        ev_emb_all = self._encode_texts(flat_events, self.encode_cfg.event_max_len, device=device)  # (sumE, H)

        # ---- split embeddings back and run per-graph GCN ----
        logits_list: List[torch.Tensor] = []
        sent_cursor = 0
        ev_cursor = 0

        for i in range(len(doc_texts)):
            S = sent_counts[i]
            E = ev_counts[i]

            s_emb = sent_emb_all[sent_cursor: sent_cursor + S]
            e_emb = ev_emb_all[ev_cursor: ev_cursor + E]
            sent_cursor += S
            ev_cursor += E

            # Node features: [doc] + sentences + events
            x = torch.cat([doc_emb[i:i+1], s_emb, e_emb], dim=0)  # (1+S+E, H)

            # Build adjacency
            adj = build_adj(num_sentences=S, events=events[i], device=device)  # (N, N)

            # GCN
            h = self.gcn(x, adj)
            doc_h = h[0]  # document node
            doc_h = self.dropout(doc_h)
            logits = self.classifier(doc_h)  # (num_labels,)
            logits_list.append(logits)

        return torch.stack(logits_list, dim=0)  # (B, num_labels)
