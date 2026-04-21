from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from sklearn.metrics import f1_score, classification_report


DEFAULT_TARGET_LABELS = ['CT+', 'CT-', 'PS+']


@dataclass
class MetricsResult:
    f1_ct_pos: float
    f1_ct_neg: float
    f1_ps_pos: float
    micro_f1: float
    macro_f1: float


def compute_f1(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    target_labels: Sequence[str] = DEFAULT_TARGET_LABELS,
) -> MetricsResult:
    # Important: if y_true contains other labels, sklearn with labels=target_labels will
    # ignore those samples in the score. This matches the common “focus on CT+/CT-/PS+” practice.
    scores = f1_score(y_true, y_pred, labels=list(target_labels), average=None, zero_division=0)
    label_to_score = {lab: float(s) for lab, s in zip(target_labels, scores)}

    micro = float(f1_score(y_true, y_pred, labels=list(target_labels), average='micro', zero_division=0))
    macro = float(f1_score(y_true, y_pred, labels=list(target_labels), average='macro', zero_division=0))

    return MetricsResult(
        f1_ct_pos=label_to_score.get('CT+', 0.0),
        f1_ct_neg=label_to_score.get('CT-', 0.0),
        f1_ps_pos=label_to_score.get('PS+', 0.0),
        micro_f1=micro,
        macro_f1=macro,
    )


def report(y_true: Sequence[str], y_pred: Sequence[str], target_labels: Sequence[str] = DEFAULT_TARGET_LABELS) -> str:
    return classification_report(y_true, y_pred, labels=list(target_labels), zero_division=0, digits=4)
