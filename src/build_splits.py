from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from sklearn.model_selection import StratifiedKFold


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def label_dist(records: list[dict[str, Any]]) -> dict[str, int]:
    return dict(Counter(r['doc_label'] for r in records))


def filter_by_labels(records: list[dict[str, Any]], keep_labels: set[str]) -> list[dict[str, Any]]:
    return [r for r in records if r.get('doc_label') in keep_labels]


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Build 10-fold cross-validation splits for DLEF (CoDE reproduction).'
    )
    parser.add_argument('--input', type=str, required=True, help='Parsed JSONL file, e.g., data/processed/chinese.jsonl')
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory for folds')
    parser.add_argument('--n_splits', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)

    # Paper reports CT+/CT-/PS+; offer filtering (recommended for strict comparability)
    parser.add_argument(
        '--focus3', action='store_true',
        help='If set, keep only CT+, CT-, PS+ for training/evaluation (recommended for strict comparability with Table 3).'
    )
    parser.add_argument(
        '--keep_labels', type=str, default='',
        help='Comma-separated labels to keep, overrides --focus3. Example: CT+,CT-,PS+,PS-,Uu'
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    records = read_jsonl(input_path)

    # Decide label set
    if args.keep_labels.strip():
        keep = {x.strip() for x in args.keep_labels.split(',') if x.strip()}
    elif args.focus3:
        keep = {'CT+', 'CT-', 'PS+'}
    else:
        keep = set(r['doc_label'] for r in records)  # keep all labels in the file

    filtered = filter_by_labels(records, keep)
    if not filtered:
        raise ValueError(f'No records remain after filtering. keep_labels={keep}')

    labels = [r['doc_label'] for r in filtered]

    # Sanity check: StratifiedKFold requires at least n_splits samples per class
    dist = Counter(labels)
    too_small = {k: v for k, v in dist.items() if v < args.n_splits}
    if too_small:
        raise ValueError(
            f'Cannot do {args.n_splits}-fold stratified CV because some classes are too small: {too_small}. '\
            'Consider --focus3 or reduce --n_splits.'
        )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    skf = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)

    report: dict[str, Any] = {
        'input': str(input_path),
        'num_records_before_filter': len(records),
        'num_records_after_filter': len(filtered),
        'kept_labels': sorted(list(keep)),
        'seed': args.seed,
        'n_splits': args.n_splits,
        'folds': {}
    }

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(filtered, labels), start=1):
        fold_dir = out_dir / f'fold_{fold_idx:02d}'
        fold_dir.mkdir(parents=True, exist_ok=True)

        train = [filtered[i] for i in train_idx]
        test = [filtered[i] for i in test_idx]

        write_jsonl(fold_dir / 'train.jsonl', train)
        write_jsonl(fold_dir / 'test.jsonl', test)

        # Also save id lists (helps strict reproducibility)
        (fold_dir / 'train_ids.txt').write_text('\n'.join(r['doc_id'] for r in train), encoding='utf-8')
        (fold_dir / 'test_ids.txt').write_text('\n'.join(r['doc_id'] for r in test), encoding='utf-8')

        report['folds'][str(fold_idx)] = {
            'train_size': len(train),
            'test_size': len(test),
            'train_label_dist': label_dist(train),
            'test_label_dist': label_dist(test),
        }

    (out_dir / 'split_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

    print(f'Built {args.n_splits}-fold splits at: {out_dir}')
    print(f'Report: {out_dir / "split_report.json"}')
    print('Kept labels:', sorted(list(keep)))


if __name__ == '__main__':
    main()
