#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash backfill_export_predictions_bilingual_v2.sh
# or override defaults:
#   PROJECT_DIR=/home/ecs-user/NLP45 \
#   ZH_OUT=/home/ecs-user/NLP45/outputs/code45_cv_zh_l20_no_llr \
#   EN_OUT=/home/ecs-user/NLP45/outputs/code45_cv_en_l20_no_llr \
#   bash backfill_export_predictions_bilingual_v2.sh

PROJECT_DIR="${PROJECT_DIR:-/home/ecs-user/NLP45}"
VENV_ACTIVATE="${VENV_ACTIVATE:-/home/ecs-user/venvs/nlp/bin/activate}"

ZH_DATA_ROOT="${ZH_DATA_ROOT:-$PROJECT_DIR/data/fold10/zh}"
EN_DATA_ROOT="${EN_DATA_ROOT:-$PROJECT_DIR/data/fold10/en}"

ZH_OUT="${ZH_OUT:-$PROJECT_DIR/outputs/code45_cv_zh_l20_no_llr}"
EN_OUT="${EN_OUT:-$PROJECT_DIR/outputs/code45_cv_en_l20_no_llr}"

DEVICE="${DEVICE:-cuda}"
AMP_DTYPE="${AMP_DTYPE:-bf16}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-16}"
MAX_SENTENCE_NODES="${MAX_SENTENCE_NODES:-64}"
MAX_EVENT_NODES="${MAX_EVENT_NODES:-32}"
DOC_MAX_LEN="${DOC_MAX_LEN:-512}"
SENT_MAX_LEN="${SENT_MAX_LEN:-96}"
EVENT_MAX_LEN="${EVENT_MAX_LEN:-16}"
BATCH_CHUNK="${BATCH_CHUNK:-64}"

if [[ -f "$VENV_ACTIVATE" ]]; then
  # shellcheck disable=SC1090
  source "$VENV_ACTIVATE"
else
  echo "[WARN] venv activate script not found: $VENV_ACTIVATE"
  echo "[WARN] continue with current python: $(command -v python || true)"
fi

cd "$PROJECT_DIR"

if ! python -m code45.train -h 2>&1 | grep -q -- '--export_only'; then
  echo "[ERROR] Current code45.train does not support --export_only."
  echo "[ERROR] Please replace code45/train.py with the latest export-enabled version first."
  exit 2
fi

mkdir -p "$ZH_OUT" "$EN_OUT"

run_one() {
  local lang="$1"
  local fold="$2"
  local data_root="$3"
  local out_root="$4"

  local fold_dir="$data_root/fold_${fold}"
  local model_dir="$out_root/fold_${fold}"
  local train_file="$fold_dir/train_docs.jsonl"
  local test_file="$fold_dir/test_docs.jsonl"
  local best_model="$model_dir/best_model.pt"

  echo "============================================================"
  echo "[INFO] lang=${lang} fold=${fold}"
  echo "[INFO] fold_dir=${fold_dir}"
  echo "[INFO] model_dir=${model_dir}"

  if [[ ! -f "$train_file" ]]; then
    echo "[WARN] missing train file: $train_file"
    return 0
  fi
  if [[ ! -f "$test_file" ]]; then
    echo "[WARN] missing test file: $test_file"
    return 0
  fi
  if [[ ! -f "$best_model" ]]; then
    echo "[WARN] missing best model: $best_model"
    return 0
  fi

  python -m code45.train \
    --train "$train_file" \
    --test "$test_file" \
    --output_dir "$model_dir" \
    --lang "$lang" \
    --device "$DEVICE" \
    --require_cuda \
    --amp_dtype "$AMP_DTYPE" \
    --eval_batch_size "$EVAL_BATCH_SIZE" \
    --max_sentence_nodes "$MAX_SENTENCE_NODES" \
    --max_event_nodes "$MAX_EVENT_NODES" \
    --doc_max_len "$DOC_MAX_LEN" \
    --sent_max_len "$SENT_MAX_LEN" \
    --event_max_len "$EVENT_MAX_LEN" \
    --batch_chunk "$BATCH_CHUNK" \
    --export_only

  local pred_jsonl="$model_dir/test_doc_predictions.jsonl"
  local label_json="$model_dir/label2id.json"
  local meta_csv="$model_dir/test_doc_meta.csv"

  if [[ -f "$pred_jsonl" && -f "$label_json" && -f "$meta_csv" ]]; then
    echo "[OK] exported:"
    echo "      $pred_jsonl"
    echo "      $label_json"
    echo "      $meta_csv"
  else
    echo "[WARN] export command finished, but expected files are missing for lang=${lang}, fold=${fold}"
  fi
}

for fold in {0..9}; do
  run_one zh "$fold" "$ZH_DATA_ROOT" "$ZH_OUT"
done

for fold in {0..9}; do
  run_one en "$fold" "$EN_DATA_ROOT" "$EN_OUT"
done

echo "============================================================"
echo "[DONE] bilingual backfill export completed."
