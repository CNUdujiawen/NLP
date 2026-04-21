from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel

from metrics import compute_f1, report as cls_report


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Determinism helps debugging; may reduce throughput.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


class JsonlTextDataset(Dataset):
    def __init__(self, records: list[dict[str, Any]], label2id: dict[str, int]):
        self.records = records
        self.label2id = label2id

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        r = self.records[idx]
        text = r.get('text', '')
        label = r.get('doc_label')
        return text, self.label2id[label]


class BertCls(nn.Module):
    def __init__(self, model_name: str, num_labels: int, dropout: float = 0.7):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, num_labels)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0]  # [CLS]
        logits = self.classifier(self.dropout(cls))
        return logits


def make_collate(tokenizer, max_length: int):
    def collate(batch):
        texts, labels = zip(*batch)
        enc = tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors='pt'
        )
        return enc['input_ids'], enc['attention_mask'], torch.tensor(labels, dtype=torch.long)

    return collate


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, id2label: dict[int, str], device: torch.device):
    model.eval()
    y_true: list[str] = []
    y_pred: list[str] = []

    for input_ids, attention_mask, labels in loader:
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device)

        logits = model(input_ids=input_ids, attention_mask=attention_mask)
        preds = torch.argmax(logits, dim=-1)

        y_true.extend([id2label[int(x)] for x in labels.detach().cpu().tolist()])
        y_pred.extend([id2label[int(x)] for x in preds.detach().cpu().tolist()])

    m = compute_f1(y_true, y_pred)
    return m, y_true, y_pred


def main() -> None:
    parser = argparse.ArgumentParser(description='BERT baseline for DLEF (CoDE reproduction).')
    parser.add_argument('--train', type=str, required=True, help='train.jsonl')
    parser.add_argument('--test', type=str, required=True, help='test.jsonl')
    parser.add_argument('--output_dir', type=str, required=True)

    parser.add_argument('--lang', type=str, choices=['zh', 'en', 'auto'], default='auto')
    parser.add_argument('--model_name', type=str, default='', help='Override HF model name.')

    parser.add_argument('--max_length', type=int, default=512)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--dropout', type=float, default=0.7)
    parser.add_argument('--weight_decay', type=float, default=0.0)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)

    train_path = Path(args.train)
    test_path = Path(args.test)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_records = read_jsonl(train_path)
    test_records = read_jsonl(test_path)

    # Infer language if needed
    lang = args.lang
    if lang == 'auto':
        # Use file name hint
        name = (train_path.as_posix() + test_path.as_posix()).lower()
        if 'chinese' in name or 'zh' in name:
            lang = 'zh'
        elif 'english' in name or 'en' in name:
            lang = 'en'
        else:
            # Fall back: look at record field
            lang = train_records[0].get('lang', 'unknown')

    if args.model_name:
        model_name = args.model_name
    else:
        model_name = 'bert-base-chinese' if lang == 'zh' else 'bert-base-uncased'

    # Labels: build from training set
    labels = sorted({r['doc_label'] for r in train_records})
    label2id = {lab: i for i, lab in enumerate(labels)}
    id2label = {i: lab for lab, i in label2id.items()}

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    train_ds = JsonlTextDataset(train_records, label2id)
    test_ds = JsonlTextDataset(test_records, label2id)

    collate = make_collate(tokenizer, max_length=args.max_length)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = BertCls(model_name=model_name, num_labels=len(labels), dropout=args.dropout).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    log = {
        'train_file': str(train_path),
        'test_file': str(test_path),
        'model_name': model_name,
        'lang': lang,
        'labels': labels,
        'hyperparams': {
            'max_length': args.max_length,
            'batch_size': args.batch_size,
            'epochs': args.epochs,
            'lr': args.lr,
            'dropout': args.dropout,
            'weight_decay': args.weight_decay,
            'seed': args.seed,
        },
        'epoch_metrics': []
    }

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for step, (input_ids, attention_mask, labels_tensor) in enumerate(train_loader, start=1):
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels_tensor = labels_tensor.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = loss_fn(logits, labels_tensor)
            loss.backward()
            optimizer.step()

            total_loss += float(loss.detach().cpu())

        avg_loss = total_loss / max(len(train_loader), 1)

        m, y_true, y_pred = evaluate(model, test_loader, id2label, device)
        epoch_record = {
            'epoch': epoch,
            'avg_train_loss': avg_loss,
            **asdict(m),
        }
        log['epoch_metrics'].append(epoch_record)

        print(f"[epoch {epoch}] loss={avg_loss:.4f} micro_f1={m.micro_f1:.4f} macro_f1={m.macro_f1:.4f} "
              f"CT+={m.f1_ct_pos:.4f} CT-={m.f1_ct_neg:.4f} PS+={m.f1_ps_pos:.4f}")

    # Final evaluation report on last epoch
    final_m = log['epoch_metrics'][-1]

    # Save model
    torch.save(model.state_dict(), out_dir / 'pytorch_model.bin')
    (out_dir / 'label2id.json').write_text(json.dumps(label2id, ensure_ascii=False, indent=2), encoding='utf-8')
    (out_dir / 'train_log.json').write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding='utf-8')

    # Save classification report (on CT+/CT-/PS+)
    # Re-run once to get y_true/y_pred for printing
    m, y_true, y_pred = evaluate(model, test_loader, id2label, device)
    (out_dir / 'classification_report.txt').write_text(cls_report(y_true, y_pred), encoding='utf-8')

    print('\nSaved to:', out_dir)
    print('Final epoch metrics:', final_m)


if __name__ == '__main__':
    main()
