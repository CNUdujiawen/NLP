from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, f1_score
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from src.data.graph_dataset import DLEFGraphDataset, collate_graph_samples, ID2LABEL_FOCUS3
from src.models.code_gcn_classifier import CoDEGCNClassifier, EncodeConfig


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_scores(y_true, y_pred) -> Dict[str, float]:
    # focus3 labels are 0,1,2
    macro = f1_score(y_true, y_pred, average="macro")
    micro = f1_score(y_true, y_pred, average="micro")
    return {"macro_f1": float(macro), "micro_f1": float(micro)}


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    all_true = []
    all_pred = []

    for batch in loader:
        labels = batch["labels"].to(device)
        logits = model(batch)
        pred = torch.argmax(logits, dim=-1)
        all_true.extend(labels.cpu().tolist())
        all_pred.extend(pred.cpu().tolist())

    scores = compute_scores(all_true, all_pred)

    # classification report
    target_names = [ID2LABEL_FOCUS3[i] for i in range(3)]
    report = classification_report(all_true, all_pred, target_names=target_names, digits=4, zero_division=0)
    scores["report"] = report
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase3: CoDE graph module (BERT init + 2-layer GCN) classifier.")
    parser.add_argument("--train", type=str, required=True)
    parser.add_argument("--test", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--lang", type=str, choices=["zh", "en"], required=True)

    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--dropout", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--doc_max_len", type=int, default=512)
    parser.add_argument("--sent_max_len", type=int, default=128)
    parser.add_argument("--event_max_len", type=int, default=32)
    parser.add_argument("--max_sentence_nodes", type=int, default=128, help="Cap sentence nodes to avoid extremely long docs.")

    parser.add_argument("--fp16", action="store_true", help="Use mixed precision (recommended on RTX 3060).")
    parser.add_argument("--warmup_ratio", type=float, default=0.0)

    args = parser.parse_args()

    set_seed(args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bert_name = "bert-base-chinese" if args.lang == "zh" else "bert-base-uncased"

    train_ds = DLEFGraphDataset(args.train, focus3=True, max_sentence_nodes=args.max_sentence_nodes)
    test_ds = DLEFGraphDataset(args.test, focus3=True, max_sentence_nodes=args.max_sentence_nodes)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_graph_samples)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_graph_samples)

    model = CoDEGCNClassifier(
        encode_cfg=EncodeConfig(
            bert_name=bert_name,
            doc_max_len=args.doc_max_len,
            sent_max_len=args.sent_max_len,
            event_max_len=args.event_max_len,
        ),
        num_labels=3,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    scaler = torch.cuda.amp.GradScaler(enabled=args.fp16)
    criterion = nn.CrossEntropyLoss()

    best_macro = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0

        for batch in train_loader:
            labels = batch["labels"].to(device)
            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=args.fp16):
                logits = model(batch)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total_loss += float(loss.item())

        avg_loss = total_loss / max(1, len(train_loader))
        scores = evaluate(model, test_loader, device)

        record = {
            "epoch": epoch,
            "train_loss": avg_loss,
            "micro_f1": scores["micro_f1"],
            "macro_f1": scores["macro_f1"],
        }
        history.append(record)

        print("=" * 80)
        print(f"Epoch {epoch} | train_loss={avg_loss:.6f} | micro_f1={scores['micro_f1']:.4f} | macro_f1={scores['macro_f1']:.4f}")
        print(scores["report"])

        # save best
        if scores["macro_f1"] > best_macro:
            best_macro = scores["macro_f1"]
            torch.save(model.state_dict(), out_dir / "best_model.pt")
            (out_dir / "best_report.txt").write_text(scores["report"], encoding="utf-8")
            (out_dir / "best_scores.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

        (out_dir / "train_log.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 80)
    print(f"Training finished. Best macro_f1={best_macro:.4f}")
    print(f"Saved to: {out_dir}")


if __name__ == "__main__":
    main()
