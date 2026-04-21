#!/usr/bin/env bash
set -euo pipefail
cd /home/ecs-user/NLP45
mkdir -p /home/ecs-user/NLP45/outputs/logs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python -m code45.run_cv \
  --splits_dir /home/ecs-user/NLP45/data/fold10/zh \
  --output_dir /home/ecs-user/NLP45/outputs/code45_cv_zh \
  --lang zh \
  --folds 0-9 \
  --epochs 3 --batch_size 2 --lr 2e-5 --weight_decay 0.0 --dropout 0.7 --seed 42 \
  --fp16 \
  --max_sentence_nodes 64 --max_event_nodes 32 \
  --doc_max_len 512 --sent_max_len 96 --event_max_len 16 --batch_chunk 8 \
  --slm_ratio 0.1 --dld_ratio 0.1 \
  --use_llr --llr_top_k 10 \
  --use_pca_jitter --pca_sigma 0.1 --pca_sample_k 512 \
  --tau 0.07 --alpha 0.1 \
  --cuda_alloc_conf expandable_segments:True \
  2>&1 | tee /home/ecs-user/NLP45/outputs/logs/code45_cv_zh.log

python -m code45.run_cv \
  --splits_dir /home/ecs-user/NLP45/data/fold10/en \
  --output_dir /home/ecs-user/NLP45/outputs/code45_cv_en \
  --lang en \
  --folds 0-9 \
  --epochs 3 --batch_size 2 --lr 2e-5 --weight_decay 0.0 --dropout 0.7 --seed 42 \
  --fp16 \
  --max_sentence_nodes 64 --max_event_nodes 32 \
  --doc_max_len 512 --sent_max_len 96 --event_max_len 16 --batch_chunk 8 \
  --slm_ratio 0.1 --dld_ratio 0.1 \
  --use_llr --llr_top_k 10 \
  --use_pca_jitter --pca_sigma 0.1 --pca_sample_k 512 \
  --tau 0.07 --alpha 0.1 \
  --cuda_alloc_conf expandable_segments:True \
  2>&1 | tee /home/ecs-user/NLP45/outputs/logs/code45_cv_en.log
