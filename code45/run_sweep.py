from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description='Run a small ablation sweep for CoDE Plan B (CV runner).')
    parser.add_argument('--splits_dir', type=str, required=True)
    parser.add_argument('--output_root', type=str, required=True)
    parser.add_argument('--lang', choices=['zh', 'en'], required=True)
    parser.add_argument('--folds', type=str, default='1-10')
    parser.add_argument('--resume', action='store_true')

    # Common training hyperparams
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--weight_decay', type=float, default=0.0)
    parser.add_argument('--dropout', type=float, default=0.7)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--fp16', action='store_true')

    # Limits (low-mem defaults for 6GB GPUs)
    parser.add_argument('--max_sentence_nodes', type=int, default=64)
    parser.add_argument('--max_event_nodes', type=int, default=32)
    parser.add_argument('--doc_max_len', type=int, default=512)
    parser.add_argument('--sent_max_len', type=int, default=96)
    parser.add_argument('--event_max_len', type=int, default=16)
    parser.add_argument('--batch_chunk', type=int, default=8)

    # Base augment params
    parser.add_argument('--slm_ratio', type=float, default=0.1)
    parser.add_argument('--dld_ratio', type=float, default=0.1)
    parser.add_argument('--llr_top_k', type=int, default=10)
    parser.add_argument('--pca_sigma', type=float, default=0.1)
    parser.add_argument('--pca_sample_k', type=int, default=512)

    # CL params
    parser.add_argument('--tau', type=float, default=0.07)
    parser.add_argument('--alpha', type=float, default=0.1)

    parser.add_argument('--cuda_alloc_conf', type=str, default='expandable_segments:True')

    args = parser.parse_args()

    splits_dir = Path(args.splits_dir)
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)

    common = [
        '--splits_dir', str(splits_dir),
        '--lang', args.lang,
        '--folds', args.folds,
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
        '--tau', str(args.tau),
        '--cuda_alloc_conf', args.cuda_alloc_conf,
    ]
    if args.fp16:
        common.append('--fp16')
    if args.resume:
        common.append('--resume')

    # Experiment matrix (aligned with Table-4-style ablations)
    exps = []

    # Full CoDE
    exps.append((
        'full',
        [
            '--slm_ratio', str(args.slm_ratio),
            '--dld_ratio', str(args.dld_ratio),
            '--use_llr', '--llr_top_k', str(args.llr_top_k),
            '--use_pca_jitter', '--pca_sigma', str(args.pca_sigma), '--pca_sample_k', str(args.pca_sample_k),
            '--alpha', str(args.alpha),
        ]
    ))

    # w/o LLR
    exps.append((
        'wo_llr',
        [
            '--slm_ratio', str(args.slm_ratio),
            '--dld_ratio', str(args.dld_ratio),
            '--use_pca_jitter', '--pca_sigma', str(args.pca_sigma), '--pca_sample_k', str(args.pca_sample_k),
            '--alpha', str(args.alpha),
        ]
    ))

    # w/o SLM
    exps.append((
        'wo_slm',
        [
            '--slm_ratio', '0.0',
            '--dld_ratio', str(args.dld_ratio),
            '--use_llr', '--llr_top_k', str(args.llr_top_k),
            '--use_pca_jitter', '--pca_sigma', str(args.pca_sigma), '--pca_sample_k', str(args.pca_sample_k),
            '--alpha', str(args.alpha),
        ]
    ))

    # w/o DLDJ (no deletion and no PCA jitter)
    exps.append((
        'wo_dldj',
        [
            '--slm_ratio', str(args.slm_ratio),
            '--dld_ratio', '0.0',
            '--use_llr', '--llr_top_k', str(args.llr_top_k),
            '--alpha', str(args.alpha),
        ]
    ))

    # w/o CL
    exps.append((
        'wo_cl',
        [
            '--slm_ratio', str(args.slm_ratio),
            '--dld_ratio', str(args.dld_ratio),
            '--use_llr', '--llr_top_k', str(args.llr_top_k),
            '--use_pca_jitter', '--pca_sigma', str(args.pca_sigma), '--pca_sample_k', str(args.pca_sample_k),
            '--alpha', '0.0',
        ]
    ))

    # Run
    for name, extra in exps:
        out_dir = out_root / name
        out_dir.mkdir(parents=True, exist_ok=True)

        cmd = [sys.executable, '-m', 'code45.run_cv', '--output_dir', str(out_dir)] + common + extra

        print('\n' + '=' * 80)
        print('Experiment:', name)
        print(' '.join(cmd))

        env = os.environ.copy()
        if args.cuda_alloc_conf:
            env['PYTORCH_CUDA_ALLOC_CONF'] = args.cuda_alloc_conf

        subprocess.run(cmd, check=True, env=env)


if __name__ == '__main__':
    main()
