# CoDE 复现：Plan B（Phase 4/5 一次性脚手架）

这份包**不覆盖**您现有的 `src/`，而是新增一个独立包：`code45/`。

它的目标很单纯：在单折上一次性跑通——

- 图（doc/sentence/event）+ 2-layer GCN
- SLM / DLD / DLJ(PCA jitter)
- LLR（OpenHowNet）
- InfoNCE 对比学习 + 分类损失

> Plan B 的代价是：第一次跑必然更“硬”，但能最快把整条链路拉起来。

## 0. 安装依赖

在 `(.venv)` 的 PyCharm Terminal：

```powershell
pip install -U numpy tqdm scikit-learn transformers
pip install -U OpenHowNet
```

## 1. 下载 OpenHowNet 数据

```powershell
python -m code45.check_openhownet
```

它会调用 `OpenHowNet.download()` 并做最小查询。

## 2. 训练（中文 fold_01）

### 2.1 先跑通（不开 LLR / PCA jitter）

```powershell
python -m code45.train `
  --train data/processed/splits_zh/fold_01/train.jsonl `
  --test  data/processed/splits_zh/fold_01/test.jsonl `
  --output_dir outputs/code45_zh_fold01 `
  --lang zh --epochs 3 --batch_size 2 --lr 2e-5 --dropout 0.7 --seed 42 `
  --slm_ratio 0.1 --dld_ratio 0.1 `
  --tau 0.07 --alpha 0.1 --fp16
```

### 2.2 启用 OpenHowNet LLR + PCA jitter

```powershell
python -m code45.train `
  --train data/processed/splits_zh/fold_01/train.jsonl `
  --test  data/processed/splits_zh/fold_01/test.jsonl `
  --output_dir outputs/code45_zh_fold01_llr_pca `
  --lang zh --epochs 3 --batch_size 2 --lr 2e-5 --dropout 0.7 --seed 42 `
  --slm_ratio 0.1 --dld_ratio 0.1 `
  --use_llr --llr_top_k 10 `
  --use_pca_jitter --pca_sigma 0.1 --pca_sample_k 512 `
  --tau 0.07 --alpha 0.1 --fp16
```

## 3. 输出

`output_dir` 下：

- `best_model.pt`
- `best_scores.json`
- `best_report.txt`
- `train_log.json`
- （启用 PCA 时）`pca_stats.pt`

## 4. 复现假设（务必写进复现记录）

1. 论文未明确给出 `tau` 与 `alpha`：默认 `tau=0.07`、`alpha=0.1`。
2. `[DEL]` token：采用“添加为 tokenizer special token + resize embedding”。
3. 中文 LLR：用 OpenHowNet 的 `get_nearest_words(..., merge=True)` 作为近似同义替换。

