from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_summary(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def main() -> None:
    parser = argparse.ArgumentParser(description='Collect cv_summary.json under a directory tree and print a markdown table.')
    parser.add_argument('--root', type=str, required=True, help='Root dir that contains experiments (each with cv_summary.json)')
    args = parser.parse_args()

    root = Path(args.root)
    paths = sorted(root.rglob('cv_summary.json'))
    if not paths:
        raise FileNotFoundError(f'No cv_summary.json found under: {root}')

    rows = []
    for p in paths:
        s = load_summary(p)
        exp = str(p.parent.relative_to(root))
        rows.append({
            'exp': exp,
            'micro': float(s.get('micro_f1_mean', 0.0)),
            'macro': float(s.get('macro_f1_mean', 0.0)),
            'ct+': float(s.get('f1_CT+_mean', 0.0)),
            'ct-': float(s.get('f1_CT-_mean', 0.0)),
            'ps+': float(s.get('f1_PS+_mean', 0.0)),
            'folds': int(s.get('n_folds', 0)),
        })

    # markdown table
    print('| exp | folds | micro_f1 | macro_f1 | F1(CT+) | F1(CT-) | F1(PS+) |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for r in rows:
        print(f"| {r['exp']} | {r['folds']} | {r['micro']:.4f} | {r['macro']:.4f} | {r['ct+']:.4f} | {r['ct-']:.4f} | {r['ps+']:.4f} |")


if __name__ == '__main__':
    main()
