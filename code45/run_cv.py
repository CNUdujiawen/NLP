from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from statistics import mean, stdev


def _fold_num(name: str) -> int | None:
    m = re.fullmatch(r'fold_(\d+)', name)
    return int(m.group(1)) if m else None


def _resolve_available_name(n: int, available: list[str]) -> str | None:
    candidates = [f'fold_{n:02d}', f'fold_{n}']
    for c in candidates:
        if c in available:
            return c
    return None


def parse_folds_spec(spec: str | None, available: list[str]) -> list[str]:
    """Parse folds spec like: '0-9', '1,2,5', 'fold_0,fold_1', or '1-10'.

    Works with both fold_0..fold_9 and fold_00..fold_09 naming.
    If the local data is zero-indexed (0..9) and the user requests '1-10',
    it is treated as the full ten folds.
    """
    available = sorted(available, key=lambda x: (_fold_num(x) is None, _fold_num(x) if _fold_num(x) is not None else x))
    if not spec or not spec.strip():
        return available

    numeric_available = sorted([n for n in (_fold_num(x) for x in available) if n is not None])
    zero_indexed_ten_fold = numeric_available == list(range(10))

    tokens = re.split(r"[\s,]+", spec.strip())
    out: list[str] = []
    requested_numbers: list[int] = []

    def add_fold_num(n: int):
        requested_numbers.append(n)
        resolved = _resolve_available_name(n, available)
        if resolved and resolved not in out:
            out.append(resolved)

    for tok in tokens:
        if not tok:
            continue
        tok = tok.strip()
        if tok.startswith('fold_'):
            if tok in available and tok not in out:
                out.append(tok)
                num = _fold_num(tok)
                if num is not None:
                    requested_numbers.append(num)
            else:
                num = _fold_num(tok)
                if num is not None:
                    add_fold_num(num)
            continue
        if '-' in tok:
            a, b = tok.split('-', 1)
            a = a.strip(); b = b.strip()
            if a.isdigit() and b.isdigit():
                start = int(a); end = int(b)
                step = 1 if start <= end else -1
                for n in range(start, end + step, step):
                    add_fold_num(n)
            continue
        if tok.isdigit():
            add_fold_num(int(tok))

    if zero_indexed_ten_fold and sorted(set(requested_numbers)) == list(range(1, 11)):
        return available

    return out if out else available


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    if len(values) == 1:
        return float(values[0]), 0.0
    return float(mean(values)), float(stdev(values))


def _resolve_split_files(fold_dir: Path) -> tuple[Path, Path]:
    train_candidates = [
        fold_dir / 'train.jsonl',
        fold_dir / 'train_docs.jsonl',
    ]
    test_candidates = [
        fold_dir / 'test.jsonl',
        fold_dir / 'test_docs.jsonl',
    ]

    train_file = next((p for p in train_candidates if p.exists()), None)
    test_file = next((p for p in test_candidates if p.exists()), None)
    if train_file is None or test_file is None:
        raise FileNotFoundError(
            f'Cannot resolve train/test files under {fold_dir}. '
            'Expected train.jsonl/test.jsonl or train_docs.jsonl/test_docs.jsonl.'
        )
    return train_file, test_file


def main() -> None:
    parser = argparse.ArgumentParser(description='Run CoDE over CV folds and aggregate metrics.')
    parser.add_argument('--splits_dir', type=str, required=True, help='Directory containing fold_* subdirs')
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory for all folds results')
    parser.add_argument('--lang', choices=['zh', 'en'], required=True)

    parser.add_argument('--folds', type=str, default='', help='Which folds to run: e.g. "0-9", "1-10", or "fold_0,fold_1". Default: all folds found.')
    parser.add_argument('--resume', action='store_true', help='Skip folds that already have best_scores.json')

    # Device / AMP
    parser.add_argument('--device', type=str, default='auto', help='auto, cpu, cuda, cuda:0 ...')
    parser.add_argument('--require_cuda', action='store_true', help='Fail fast if CUDA is not available.')
    parser.add_argument('--amp_dtype', choices=['auto', 'bf16', 'fp16', 'none'], default='auto')
    parser.add_argument('--eval_batch_size', type=int, default=8)

    # Training hyperparams
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--weight_decay', type=float, default=0.0)
    parser.add_argument('--dropout', type=float, default=0.7)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--fp16', action='store_true', help='Backward-compatible flag; equivalent to --amp_dtype fp16.')

    # Graph/text limits
    parser.add_argument('--max_sentence_nodes', type=int, default=64)
    parser.add_argument('--max_event_nodes', type=int, default=32)
    parser.add_argument('--doc_max_len', type=int, default=512)
    parser.add_argument('--sent_max_len', type=int, default=96)
    parser.add_argument('--event_max_len', type=int, default=16)
    parser.add_argument('--batch_chunk', type=int, default=8)

    # Augment + CL
    parser.add_argument('--slm_ratio', type=float, default=0.1)
    parser.add_argument('--dld_ratio', type=float, default=0.1)
    parser.add_argument('--del_token', type=str, default='[DEL]')

    parser.add_argument('--use_llr', action='store_true')
    parser.add_argument('--llr_top_k', type=int, default=10)

    parser.add_argument('--use_pca_jitter', action='store_true')
    parser.add_argument('--pca_sigma', type=float, default=0.1)
    parser.add_argument('--pca_sample_k', type=int, default=512)

    parser.add_argument('--tau', type=float, default=0.07)
    parser.add_argument('--alpha', type=float, default=0.1)

    parser.add_argument(
        '--cuda_alloc_conf',
        type=str,
        default='',
        help='Optional: set PYTORCH_CUDA_ALLOC_CONF for each fold subprocess (e.g. "expandable_segments:True").',
    )

    args = parser.parse_args()

    splits_dir = Path(args.splits_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    available = sorted([p.name for p in splits_dir.glob('fold_*') if p.is_dir()], key=lambda x: (_fold_num(x) is None, _fold_num(x) if _fold_num(x) is not None else x))
    if not available:
        raise FileNotFoundError(f'No fold_* directories found under: {splits_dir}')

    fold_names = parse_folds_spec(args.folds, available)
    per_fold: list[dict[str, float]] = []

    amp_dtype = 'fp16' if args.fp16 and args.amp_dtype == 'auto' else args.amp_dtype

    for fold_name in fold_names:
        fold_dir = splits_dir / fold_name
        train_file, test_file = _resolve_split_files(fold_dir)
        fold_out = out_dir / fold_name
        fold_out.mkdir(parents=True, exist_ok=True)

        best_scores_path = fold_out / 'best_scores.json'
        if args.resume and best_scores_path.exists():
            scores = json.loads(best_scores_path.read_text(encoding='utf-8'))
            scores['fold'] = fold_name
            per_fold.append(scores)
            print('\n' + '=' * 80)
            print(f'Skip {fold_name} (resume):', best_scores_path)
            continue

        cmd: list[str] = [
            sys.executable, '-m', 'code45.train',
            '--train', str(train_file),
            '--test', str(test_file),
            '--output_dir', str(fold_out),
            '--lang', args.lang,
            '--device', args.device,
            '--amp_dtype', amp_dtype,
            '--eval_batch_size', str(args.eval_batch_size),
            '--epochs', str(args.epochs),
            '--batch_size', str(args.batch_size),
            '--lr', str(args.lr),
            '--weight_decay', str(args.weight_decay),
            '--dropout', str(args.dropout),
            '--seed', str(args.seed),
            '--max_sentence_nodes', str(args.max_sentence_nodes),
            '--max_event_nodes', str(args.max_event_nodes),
            '--doc_max_len', str(args.doc_max_len),
            '--sent_max_len', str(args.sent_max_len),
            '--event_max_len', str(args.event_max_len),
            '--batch_chunk', str(args.batch_chunk),
            '--slm_ratio', str(args.slm_ratio),
            '--dld_ratio', str(args.dld_ratio),
            '--del_token', args.del_token,
            '--tau', str(args.tau),
            '--alpha', str(args.alpha),
        ]
        if args.require_cuda:
            cmd.append('--require_cuda')
        if args.use_llr:
            cmd += ['--use_llr', '--llr_top_k', str(args.llr_top_k)]
        if args.use_pca_jitter:
            cmd += ['--use_pca_jitter', '--pca_sigma', str(args.pca_sigma), '--pca_sample_k', str(args.pca_sample_k)]

        env = os.environ.copy()
        if args.cuda_alloc_conf:
            env['PYTORCH_CUDA_ALLOC_CONF'] = args.cuda_alloc_conf

        print('\n' + '=' * 80)
        print('Running', fold_name)
        print('Train file:', train_file)
        print('Test file :', test_file)
        print(' '.join(cmd))
        subprocess.run(cmd, check=True, env=env)

        if not best_scores_path.exists():
            raise FileNotFoundError(f'Expected best_scores.json not found: {best_scores_path}')

        scores = json.loads(best_scores_path.read_text(encoding='utf-8'))
        scores['fold'] = fold_name
        per_fold.append(scores)

    keys = ['micro_f1', 'macro_f1', 'f1_CT+', 'f1_CT-', 'f1_PS+']
    agg: dict[str, object] = {
        'n_folds': len(per_fold),
        'splits_dir': str(splits_dir),
        'output_dir': str(out_dir),
        'config': {
            'lang': args.lang,
            'device': args.device,
            'require_cuda': bool(args.require_cuda),
            'amp_dtype': amp_dtype,
            'eval_batch_size': args.eval_batch_size,
            'epochs': args.epochs,
            'batch_size': args.batch_size,
            'lr': args.lr,
            'weight_decay': args.weight_decay,
            'dropout': args.dropout,
            'seed': args.seed,
            'max_sentence_nodes': args.max_sentence_nodes,
            'max_event_nodes': args.max_event_nodes,
            'doc_max_len': args.doc_max_len,
            'sent_max_len': args.sent_max_len,
            'event_max_len': args.event_max_len,
            'batch_chunk': args.batch_chunk,
            'slm_ratio': args.slm_ratio,
            'dld_ratio': args.dld_ratio,
            'use_llr': bool(args.use_llr),
            'llr_top_k': args.llr_top_k,
            'use_pca_jitter': bool(args.use_pca_jitter),
            'pca_sigma': args.pca_sigma,
            'pca_sample_k': args.pca_sample_k,
            'tau': args.tau,
            'alpha': args.alpha,
            'cuda_alloc_conf': args.cuda_alloc_conf,
        },
        'per_fold': per_fold,
    }

    for k in keys:
        vals = [float(m.get(k, 0.0)) for m in per_fold]
        m, s = _mean_std(vals)
        agg[f'{k}_mean'] = m
        agg[f'{k}_std'] = s

    out_path = out_dir / 'cv_summary.json'
    out_path.write_text(json.dumps(agg, ensure_ascii=False, indent=2), encoding='utf-8')

    print('\n' + '=' * 80)
    print('CV summary written to:', out_path)
    print(json.dumps({
        'micro_f1_mean': agg['micro_f1_mean'],
        'macro_f1_mean': agg['macro_f1_mean'],
        'f1_CT+_mean': agg['f1_CT+_mean'],
        'f1_CT-_mean': agg['f1_CT-_mean'],
        'f1_PS+_mean': agg['f1_PS+_mean'],
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
