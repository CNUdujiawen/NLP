#!/usr/bin/env bash
set -euo pipefail
FOLD="${1:-0}"
cd /home/ecs-user/NLP45
mkdir -p /home/ecs-user/NLP45/outputs/logs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python -m code45.train \
  --train /home/ecs-user/NLP45/data/fold10/zh/fold_${FOLD}/train_docs.jsonl \
  --test  /home/ecs-user/NLP45/data/fold10/zh/fold_${FOLD}/test_docs.jsonl \
  --output_dir /home/ecs-user/NLP45/outputs/code45_zh_fold${FOLD} \
  --lang zh \
  --epochs 3 --batch_size 2 --lr 2e-5 --weight_decay 0.0 --dropout 0.7 --seed 42 \
  --max_sentence_nodes 64 --max_event_nodes 32 \
  --doc_max_len 512 --sent_max_len 96 --event_max_len 16 --batch_chunk 8 \
  --slm_ratio 0.1 --dld_ratio 0.1 \
  --use_llr --llr_top_k 10 \
  --use_pca_jitter --pca_sigma 0.1 --pca_sample_k 512 \
  --tau 0.07 --alpha 0.1 --fp16 \
  2>&1 | tee /home/ecs-user/NLP45/outputs/logs/code45_zh_fold${FOLD}.log

python -m code45.train \
  --train /home/ecs-user/NLP45/data/fold10/en/fold_${FOLD}/train_docs.jsonl \
  --test  /home/ecs-user/NLP45/data/fold10/en/fold_${FOLD}/test_docs.jsonl \
  --output_dir /home/ecs-user/NLP45/outputs/code45_en_fold${FOLD} \
  --lang en \
  --epochs 3 --batch_size 2 --lr 2e-5 --weight_decay 0.0 --dropout 0.7 --seed 42 \
  --max_sentence_nodes 64 --max_event_nodes 32 \
  --doc_max_len 512 --sent_max_len 96 --event_max_len 16 --batch_chunk 8 \
  --slm_ratio 0.1 --dld_ratio 0.1 \
  --use_llr --llr_top_k 10 \
  --use_pca_jitter --pca_sigma 0.1 --pca_sample_k 512 \
  --tau 0.07 --alpha 0.1 --fp16 \
  2>&1 | tee /home/ecs-user/NLP45/outputs/logs/code45_en_fold${FOLD}.log
