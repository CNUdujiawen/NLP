from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
import sys


import subprocess


def main() -> None:
    parser = argparse.ArgumentParser(description='Run BERT baseline over CV folds and aggregate metrics.')
    parser.add_argument('--splits_dir', type=str, required=True, help='Directory containing fold_XX/train.jsonl and test.jsonl')
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory for all folds results')

    parser.add_argument('--lang', type=str, choices=['zh', 'en', 'auto'], default='auto')
    parser.add_argument('--model_name', type=str, default='')

    parser.add_argument('--max_length', type=int, default=512)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--dropout', type=float, default=0.7)
    parser.add_argument('--weight_decay', type=float, default=0.0)
    parser.add_argument('--seed', type=int, default=42)

    args = parser.parse_args()

    splits_dir = Path(args.splits_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fold_dirs = sorted([p for p in splits_dir.glob('fold_*') if p.is_dir()])
    if not fold_dirs:
        raise FileNotFoundError(f'No fold_* directories found under: {splits_dir}')

    fold_metrics = []

    for fold_dir in fold_dirs:
        train_file = fold_dir / 'train.jsonl'
        test_file = fold_dir / 'test.jsonl'
        fold_name = fold_dir.name
        fold_out = out_dir / fold_name
        fold_out.mkdir(parents=True, exist_ok=True)

        cmd = [
            sys.executable, str(Path(__file__).parent / 'train_bert_baseline.py'),
            '--train', str(train_file),
            '--test', str(test_file),
            '--output_dir', str(fold_out),
            '--lang', args.lang,
            '--max_length', str(args.max_length),
            '--batch_size', str(args.batch_size),
            '--epochs', str(args.epochs),
            '--lr', str(args.lr),
            '--dropout', str(args.dropout),
            '--weight_decay', str(args.weight_decay),
            '--seed', str(args.seed),
        ]
        if args.model_name:
            cmd += ['--model_name', args.model_name]

        print('\n' + '=' * 80)
        print('Running', fold_name)
        print(' '.join(cmd))
        subprocess.run(cmd, check=True)

        log_path = fold_out / 'train_log.json'
        log = json.loads(log_path.read_text(encoding='utf-8'))
        last = log['epoch_metrics'][-1]
        fold_metrics.append({
            'fold': fold_name,
            'micro_f1': last['micro_f1'],
            'macro_f1': last['macro_f1'],
            'f1_ct_pos': last['f1_ct_pos'],
            'f1_ct_neg': last['f1_ct_neg'],
            'f1_ps_pos': last['f1_ps_pos'],
        })

    # Aggregate
    agg = {
        'n_folds': len(fold_metrics),
        'micro_f1_mean': mean([m['micro_f1'] for m in fold_metrics]),
        'macro_f1_mean': mean([m['macro_f1'] for m in fold_metrics]),
        'f1_ct_pos_mean': mean([m['f1_ct_pos'] for m in fold_metrics]),
        'f1_ct_neg_mean': mean([m['f1_ct_neg'] for m in fold_metrics]),
        'f1_ps_pos_mean': mean([m['f1_ps_pos'] for m in fold_metrics]),
        'per_fold': fold_metrics,
    }

    (out_dir / 'cv_summary.json').write_text(json.dumps(agg, ensure_ascii=False, indent=2), encoding='utf-8')

    print('\n' + '=' * 80)
    print('CV summary written to:', out_dir / 'cv_summary.json')
    print(json.dumps(agg, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
