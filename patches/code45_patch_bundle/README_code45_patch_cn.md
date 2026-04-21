# NLP45 / code45 数据格式兼容补丁

这个补丁做两件事：

1. `code45/data/dataset.py`
   - 兼容两种输入：
     - 旧格式：`train.jsonl` / `test.jsonl`
     - 现格式：`train_docs.jsonl` / `test_docs.jsonl`，并自动拼接同目录的 `*_mentions.jsonl`
2. `code45/run_cv.py`
   - 兼容 `fold_0 ... fold_9`
   - 自动识别 `train_docs.jsonl` / `test_docs.jsonl`

## 用法

把以下 4 个文件上传到服务器任意目录，例如 `/home/ecs-user/NLP45/patches/`：

- `dataset.py`
- `run_cv.py`
- `apply_code45_data_patch.sh`
- `run_code45_cv_both_fold10_dirs.sh`

然后执行：

```bash
cd /home/ecs-user/NLP45/patches
bash apply_code45_data_patch.sh /home/ecs-user/NLP45/patches
```

补丁会先备份原文件，再覆盖：

- `/home/ecs-user/NLP45/code45/data/dataset.py`
- `/home/ecs-user/NLP45/code45/run_cv.py`

## 运行十折

```bash
cd /home/ecs-user/NLP45
bash /home/ecs-user/NLP45/patches/run_code45_cv_both_fold10_dirs.sh
```

## 单折运行

```bash
cd /home/ecs-user/NLP45
bash /home/ecs-user/NLP45/patches/run_code45_single_fold_both_raw.sh 0
```
