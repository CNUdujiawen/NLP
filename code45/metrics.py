from __future__ import annotations

from typing import Sequence

from sklearn.metrics import classification_report, f1_score

TARGET_LABELS = ['CT+', 'CT-', 'PS+']


def compute_metrics(y_true: Sequence[str], y_pred: Sequence[str]) -> dict[str, float]:
    per_label = f1_score(y_true, y_pred, labels=TARGET_LABELS, average=None, zero_division=0)
    out = {f"f1_{lab}": float(v) for lab, v in zip(TARGET_LABELS, per_label)}
    out['micro_f1'] = float(f1_score(y_true, y_pred, labels=TARGET_LABELS, average='micro', zero_division=0))
    out['macro_f1'] = float(f1_score(y_true, y_pred, labels=TARGET_LABELS, average='macro', zero_division=0))
    return out


def compute_report(y_true: Sequence[str], y_pred: Sequence[str]) -> str:
    return classification_report(y_true, y_pred, labels=TARGET_LABELS, digits=4, zero_division=0)
