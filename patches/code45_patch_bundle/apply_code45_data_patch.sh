#!/usr/bin/env bash
set -euo pipefail
ROOT="/home/ecs-user/NLP45"
CODE_DIR="$ROOT/code45"
BACKUP_DIR="$ROOT/backup_code45_$(date +%Y%m%d_%H%M%S)"
PATCH_SRC_DIR="${1:-$(pwd)}"

if [[ ! -d "$CODE_DIR" ]]; then
  echo "[ERR] code45 package directory not found: $CODE_DIR" >&2
  exit 1
fi

mkdir -p "$BACKUP_DIR/data"
cp "$CODE_DIR/data/dataset.py" "$BACKUP_DIR/data/dataset.py"
cp "$CODE_DIR/run_cv.py" "$BACKUP_DIR/run_cv.py"

echo "[INFO] backup saved to: $BACKUP_DIR"
cp "$PATCH_SRC_DIR/dataset.py" "$CODE_DIR/data/dataset.py"
cp "$PATCH_SRC_DIR/run_cv.py" "$CODE_DIR/run_cv.py"

echo "[OK] Patched:"
echo "  - $CODE_DIR/data/dataset.py"
echo "  - $CODE_DIR/run_cv.py"
