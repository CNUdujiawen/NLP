from __future__ import annotations

import argparse
import csv
import json
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoTokenizer

from code45.augment.dld import apply_dld
from code45.augment.llr_openhownet import OpenHowNetSynonymReplacer
from code45.augment.pca_jitter import PCAStats, apply_pca_jitter, compute_pca
from code45.augment.slm import apply_slm
from code45.contrastive import info_nce
from code45.data.dataset import DLEF3Dataset, LABELS_3
from code45.metrics import compute_metrics, compute_report
from code45.models.code_model import CoDEModel
from code45.utils.io import read_jsonl, write_json
from code45.utils.seed import set_seed

LABELS_5 = ['CT+', 'CT-', 'PS+', 'PS-', 'Uu']
LABEL2ID_5 = {label: idx for idx, label in enumerate(LABELS_5)}
PAD_LOGIT_VALUE = -1e9


@dataclass
class ViewData:
    doc_text: str
    sent_texts: list[str]
    event_texts: list[str]
    event_sent_idx: list[int]


@dataclass
class ExportSample:
    doc_id: str
    label: str
    label_id: int
    lang: str
    text: str
    sentences: list[dict[str, Any]]
    events: list[dict[str, Any]]


def _use_live_tqdm() -> bool:
    try:
        return bool(sys.stderr.isatty())
    except Exception:
        return False


def _print_epoch_progress(epoch: int, num_batches: int, avg_loss: float, avg_cls: float, avg_ctr: float) -> None:
    total = max(1, num_batches)
    print(
        f"train ep{epoch}: 100%|██████████| {total}/{total} "
        f"[loss={avg_loss:.4f}, cls={avg_cls:.4f}, ctr={avg_ctr:.4f}]"
    )


def build_adj(num_sent: int, num_event: int, event_sent_indices: list[int]) -> torch.Tensor:
    n_nodes = 1 + num_sent + num_event
    adj = torch.zeros((n_nodes, n_nodes), dtype=torch.float32)

    for i in range(num_sent - 1):
        a = 1 + i
        b = 1 + i + 1
        adj[a, b] = 1
        adj[b, a] = 1

    for event_idx, sent_idx in enumerate(event_sent_indices):
        if sent_idx < 0 or sent_idx >= num_sent:
            continue
        ev = 1 + num_sent + event_idx
        s = 1 + sent_idx
        adj[ev, s] = 1
        adj[s, ev] = 1
        adj[0, ev] = 1
        adj[ev, 0] = 1

    adj.fill_diagonal_(1)
    deg = adj.sum(dim=1)
    deg_inv_sqrt = torch.pow(deg, -0.5)
    deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
    d = torch.diag(deg_inv_sqrt)
    return d @ adj @ d


def resolve_device(device_arg: str, require_cuda: bool) -> torch.device:
    device_arg = (device_arg or 'auto').strip().lower()
    cuda_available = torch.cuda.is_available()

    if device_arg == 'auto':
        if cuda_available:
            return torch.device('cuda')
        if require_cuda:
            raise RuntimeError(
                'CUDA is not available, but --require_cuda was set. '
                'Run `python -m code45.diagnose_cuda` and inspect torch.cuda.is_available().'
            )
        return torch.device('cpu')

    if device_arg.startswith('cuda'):
        if not cuda_available:
            raise RuntimeError(
                f'Device "{device_arg}" was requested, but torch.cuda.is_available() is False. '
                'Run `python -m code45.diagnose_cuda` and check the driver / CUDA runtime.'
            )
        return torch.device(device_arg)

    if device_arg == 'cpu':
        return torch.device('cpu')

    raise ValueError(f'Unsupported --device value: {device_arg}')


def _bf16_supported(device: torch.device) -> bool:
    if device.type != 'cuda':
        return False
    fn = getattr(torch.cuda, 'is_bf16_supported', None)
    if callable(fn):
        try:
            return bool(fn())
        except Exception:
            pass
    major, _minor = torch.cuda.get_device_capability(device)
    return major >= 8


def configure_runtime(device: torch.device, amp_dtype_arg: str) -> tuple[bool, torch.dtype | None, bool, str]:
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        try:
            torch.set_float32_matmul_precision('high')
        except Exception:
            pass

    amp_dtype_arg = (amp_dtype_arg or 'auto').lower()
    if device.type != 'cuda' or amp_dtype_arg == 'none':
        return False, None, False, 'none'

    chosen = amp_dtype_arg
    if chosen == 'auto':
        chosen = 'bf16' if _bf16_supported(device) else 'fp16'

    if chosen == 'bf16':
        return True, torch.bfloat16, False, 'bf16'
    if chosen == 'fp16':
        return True, torch.float16, True, 'fp16'

    raise ValueError(f'Unsupported AMP dtype: {amp_dtype_arg}')


def build_runtime_info(device: torch.device, amp_name: str) -> dict[str, Any]:
    info: dict[str, Any] = {
        'torch_version': torch.__version__,
        'torch_cuda_version': torch.version.cuda,
        'cuda_available': bool(torch.cuda.is_available()),
        'cuda_device_count': int(torch.cuda.device_count()),
        'selected_device': str(device),
        'amp_dtype': amp_name,
    }

    if device.type == 'cuda':
        idx = device.index if device.index is not None else torch.cuda.current_device()
        prop = torch.cuda.get_device_properties(idx)
        info.update({
            'device_name': torch.cuda.get_device_name(idx),
            'compute_capability': f'{prop.major}.{prop.minor}',
            'total_memory_gb': round(prop.total_memory / (1024 ** 3), 2),
            'bf16_supported': _bf16_supported(device),
        })

    return info


def _make_autocast(device: torch.device, enabled: bool, amp_dtype: torch.dtype | None):
    if device.type == 'cuda' and enabled and amp_dtype is not None:
        return torch.amp.autocast(device_type='cuda', dtype=amp_dtype)
    return nullcontext()


def _make_grad_scaler(use_grad_scaler: bool):
    try:
        return torch.amp.GradScaler('cuda', enabled=use_grad_scaler)
    except Exception:
        return torch.cuda.amp.GradScaler(enabled=use_grad_scaler)


def encode_texts(
    model: CoDEModel,
    tokenizer: AutoTokenizer,
    texts: list[str],
    max_len: int,
    device: torch.device,
    batch_chunk: int = 32,
    slm_ratio: float = 0.0,
) -> torch.Tensor:
    if not texts:
        return torch.empty((0, model.bert.config.hidden_size), device=device)

    cls_list: list[torch.Tensor] = []
    mask_token_id = tokenizer.mask_token_id
    special_ids = {tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id}

    chunk_size = max(1, batch_chunk)
    for i in range(0, len(texts), chunk_size):
        chunk = texts[i:i + chunk_size]
        enc = tokenizer(chunk, padding=True, truncation=True, max_length=max_len, return_tensors='pt')
        input_ids = enc['input_ids'].to(device, non_blocking=True)
        attn = enc['attention_mask'].to(device, non_blocking=True)

        if slm_ratio > 0 and mask_token_id is not None:
            input_ids = apply_slm(
                input_ids,
                attn,
                mask_token_id=mask_token_id,
                ratio=slm_ratio,
                special_token_ids=special_ids,
            )

        out = model.bert(input_ids=input_ids, attention_mask=attn)
        cls = out.last_hidden_state[:, 0, :]
        cls_list.append(cls)

    return torch.cat(cls_list, dim=0)


def make_view(
    sample: Any,
    augmented: bool,
    del_token: str,
    slm_ratio: float,
    dld_ratio: float,
    llr: OpenHowNetSynonymReplacer | None,
) -> ViewData:
    sent_texts = [s['text'] for s in sample.sentences]

    if augmented:
        doc_text = apply_dld(sent_texts, ratio=dld_ratio, del_token=del_token)
    else:
        doc_text = "\n".join(sent_texts)

    sent_id_to_idx = {s['sentence_id']: i for i, s in enumerate(sample.sentences)}
    event_texts: list[str] = []
    event_sent_idx: list[int] = []

    for e in sample.events:
        t = (e.get('event_text') or e.get('text') or e.get('trigger') or '').strip()
        if augmented and llr is not None:
            t = llr.replace(t, p=1.0)
        event_texts.append(t if t else '[UNK]')
        event_sent_idx.append(sent_id_to_idx.get(e.get('sentence_id', ''), -1))

    _ = slm_ratio  # sentence masking is applied during encoding

    return ViewData(
        doc_text=doc_text,
        sent_texts=sent_texts,
        event_texts=event_texts,
        event_sent_idx=event_sent_idx,
    )


def encode_batch_views(
    model: CoDEModel,
    tokenizer: AutoTokenizer,
    views: list[ViewData],
    device: torch.device,
    slm_ratio: float,
    pca: PCAStats | None,
    pca_sigma: float,
    doc_max_len: int,
    sent_max_len: int,
    event_max_len: int,
    batch_chunk: int,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    if not views:
        return []

    doc_texts = [v.doc_text for v in views]
    doc_chunk = min(max(1, len(doc_texts)), max(1, batch_chunk))
    doc_embs = encode_texts(
        model=model,
        tokenizer=tokenizer,
        texts=doc_texts,
        max_len=doc_max_len,
        device=device,
        batch_chunk=doc_chunk,
        slm_ratio=0.0,
    )

    if pca is not None and pca_sigma > 0:
        doc_embs = torch.stack([apply_pca_jitter(doc_embs[i], pca=pca, sigma=pca_sigma) for i in range(doc_embs.size(0))], dim=0)

    sent_counts: list[int] = []
    all_sent_texts: list[str] = []
    for v in views:
        sent_counts.append(len(v.sent_texts))
        all_sent_texts.extend(v.sent_texts)

    sent_embs = encode_texts(
        model=model,
        tokenizer=tokenizer,
        texts=all_sent_texts,
        max_len=sent_max_len,
        device=device,
        batch_chunk=batch_chunk,
        slm_ratio=slm_ratio,
    )

    event_counts: list[int] = []
    all_event_texts: list[str] = []
    for v in views:
        event_counts.append(len(v.event_texts))
        all_event_texts.extend(v.event_texts)

    ev_embs = encode_texts(
        model=model,
        tokenizer=tokenizer,
        texts=all_event_texts,
        max_len=event_max_len,
        device=device,
        batch_chunk=batch_chunk,
        slm_ratio=0.0,
    )

    graphs: list[tuple[torch.Tensor, torch.Tensor]] = []
    sent_off = 0
    event_off = 0
    for i, v in enumerate(views):
        ns = sent_counts[i]
        ne = event_counts[i]

        cur_sent_emb = sent_embs[sent_off: sent_off + ns]
        cur_ev_emb = ev_embs[event_off: event_off + ne]

        node_feats = torch.cat([doc_embs[i].unsqueeze(0), cur_sent_emb, cur_ev_emb], dim=0)
        adj_norm = build_adj(num_sent=ns, num_event=ne, event_sent_indices=v.event_sent_idx)
        adj_norm = adj_norm.to(device=device, dtype=node_feats.dtype)

        graphs.append((node_feats, adj_norm))
        sent_off += ns
        event_off += ne

    return graphs


def compute_pca_from_train(
    model: CoDEModel,
    tokenizer: AutoTokenizer,
    train_ds: DLEF3Dataset,
    device: torch.device,
    sample_k: int,
    doc_max_len: int,
    batch_chunk: int,
) -> PCAStats:
    k = min(sample_k, len(train_ds))
    idx = torch.randperm(len(train_ds))[:k].tolist()
    texts = [train_ds[i].text for i in idx]

    model.eval()
    with torch.inference_mode():
        embs = encode_texts(
            model=model,
            tokenizer=tokenizer,
            texts=texts,
            max_len=doc_max_len,
            device=device,
            batch_chunk=min(max(1, batch_chunk), 8),
            slm_ratio=0.0,
        ).detach().cpu()

    return compute_pca(embs)


def evaluate(
    model: CoDEModel,
    tokenizer: AutoTokenizer,
    ds: DLEF3Dataset,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype | None,
    eval_batch_size: int,
    doc_max_len: int,
    sent_max_len: int,
    event_max_len: int,
    batch_chunk: int,
) -> tuple[dict[str, float], str]:
    y_true: list[str] = []
    y_pred: list[str] = []

    model.eval()
    with torch.inference_mode():
        batches = [list(range(i, min(i + eval_batch_size, len(ds)))) for i in range(0, len(ds), eval_batch_size)]
        iterator = tqdm(batches, desc='eval', leave=False, disable=not _use_live_tqdm())
        for batch_ids in iterator:
            samples = [ds[i] for i in batch_ids]
            views = [
                make_view(
                    sample=s,
                    augmented=False,
                    del_token='[DEL]',
                    slm_ratio=0.0,
                    dld_ratio=0.0,
                    llr=None,
                )
                for s in samples
            ]

            with _make_autocast(device=device, enabled=amp_enabled, amp_dtype=amp_dtype):
                graphs = encode_batch_views(
                    model=model,
                    tokenizer=tokenizer,
                    views=views,
                    device=device,
                    slm_ratio=0.0,
                    pca=None,
                    pca_sigma=0.0,
                    doc_max_len=doc_max_len,
                    sent_max_len=sent_max_len,
                    event_max_len=event_max_len,
                    batch_chunk=batch_chunk,
                )

                for s, (node, adj) in zip(samples, graphs):
                    _, logits = model(node, adj)
                    pred_id = int(torch.argmax(logits).item())
                    y_true.append(s.label)
                    y_pred.append(LABELS_3[pred_id])

    metrics = compute_metrics(y_true, y_pred)
    report = compute_report(y_true, y_pred)
    return metrics, report


def _looks_like_processed_format(record: dict[str, Any]) -> bool:
    sentences = record.get('sentences', [])
    if sentences and isinstance(sentences, list) and isinstance(sentences[0], dict):
        return True
    if 'events' in record and isinstance(record.get('events'), list):
        return True
    return False


def _infer_mentions_path(path: Path) -> Path | None:
    name = path.name
    if name.endswith('_docs.jsonl'):
        return path.with_name(name.replace('_docs.jsonl', '_mentions.jsonl'))
    if name == 'train.jsonl':
        candidate = path.with_name('train_mentions.jsonl')
        return candidate if candidate.exists() else None
    if name == 'test.jsonl':
        candidate = path.with_name('test_mentions.jsonl')
        return candidate if candidate.exists() else None
    if 'docs' in name:
        return path.with_name(name.replace('docs', 'mentions'))
    return None


def _infer_lang(path: Path) -> str:
    parts = {p.lower() for p in path.parts}
    if 'zh' in parts or 'dlef_v1_zh' in parts:
        return 'zh'
    if 'en' in parts or 'dlef_v1_en' in parts:
        return 'en'
    return 'unknown'


def _load_export_records_processed(
    path: Path,
    records: list[dict[str, Any]],
    max_sentence_nodes: int,
    max_event_nodes: int,
) -> list[ExportSample]:
    out: list[ExportSample] = []
    for r in records:
        label = str(r.get('doc_label') or r.get('label') or '')
        lang = str(r.get('lang') or r.get('language') or _infer_lang(path))
        sentences_all = r.get('sentences', [])
        content_sentences = [s for s in sentences_all if s.get('is_content', True)]
        content_sentences = content_sentences[: max_sentence_nodes]
        kept_sentence_ids = {s.get('sentence_id') for s in content_sentences}
        events_all = r.get('events', [])
        events = [e for e in events_all if e.get('sentence_id') in kept_sentence_ids]
        events = events[: max_event_nodes]
        text = "\n".join([(s.get('text') or '').strip() for s in content_sentences if (s.get('text') or '').strip()])
        out.append(
            ExportSample(
                doc_id=str(r['doc_id']),
                label=label,
                label_id=int(LABEL2ID_5.get(label, -1)),
                lang=lang,
                text=text,
                sentences=content_sentences,
                events=events,
            )
        )
    return out


def _load_export_records_docs_mentions(
    path: Path,
    docs: list[dict[str, Any]],
    mentions: list[dict[str, Any]],
    max_sentence_nodes: int,
    max_event_nodes: int,
) -> list[ExportSample]:
    default_lang = _infer_lang(path)
    mentions_by_doc: dict[str, list[dict[str, Any]]] = {}
    for m in mentions:
        doc_id = str(m.get('doc_id', ''))
        if not doc_id:
            continue
        mentions_by_doc.setdefault(doc_id, []).append(m)

    for doc_id in mentions_by_doc:
        mentions_by_doc[doc_id].sort(
            key=lambda x: (
                int(x.get('sentence_index', 10**9)),
                int(x.get('event_index_in_sentence', 10**9)),
                int(x.get('event_start', 10**9)),
                str(x.get('event_id', '')),
            )
        )

    out: list[ExportSample] = []
    for d in docs:
        label = str(d.get('doc_label') or d.get('label') or '')
        doc_id = str(d['doc_id'])
        lang = str(d.get('language') or d.get('lang') or default_lang or 'unknown')

        sentence_texts = d.get('sentences') or []
        sentence_ids = d.get('sentence_ids') or [f'{doc_id}_s{i}' for i in range(len(sentence_texts))]
        if len(sentence_ids) != len(sentence_texts):
            fixed_ids = list(sentence_ids[: len(sentence_texts)])
            while len(fixed_ids) < len(sentence_texts):
                fixed_ids.append(f'{doc_id}_s{len(fixed_ids)}')
            sentence_ids = fixed_ids

        sentences: list[dict[str, Any]] = []
        for i, (sid, sent) in enumerate(zip(sentence_ids, sentence_texts)):
            text = str(sent).strip()
            if not text:
                continue
            sentences.append({
                'sentence_id': str(sid),
                'sentence_index': i,
                'text': text,
                'is_content': True,
            })

        sentences = sentences[: max_sentence_nodes]
        kept_sentence_ids = {s['sentence_id'] for s in sentences}
        doc_mentions = mentions_by_doc.get(doc_id, [])
        events: list[dict[str, Any]] = []
        for m in doc_mentions:
            sid = str(m.get('sentence_id', ''))
            if sid not in kept_sentence_ids:
                continue
            ev_text = str(m.get('event_text') or '').strip()
            if not ev_text:
                marked_sentence = str(m.get('marked_sentence') or '')
                ev_text = marked_sentence or '[UNK]'
            events.append({
                'event_id': str(m.get('event_id') or ''),
                'sentence_id': sid,
                'sentence_index': int(m.get('sentence_index', -1)) if str(m.get('sentence_index', '')).strip() else -1,
                'event_index_in_sentence': int(m.get('event_index_in_sentence', -1)) if str(m.get('event_index_in_sentence', '')).strip() else -1,
                'event_text': ev_text,
                'text': ev_text,
                'trigger': ev_text,
                'event_label': m.get('event_label'),
            })

        events = events[: max_event_nodes]
        text = "\n".join(s['text'] for s in sentences)
        out.append(
            ExportSample(
                doc_id=doc_id,
                label=label,
                label_id=int(LABEL2ID_5.get(label, -1)),
                lang=lang,
                text=text,
                sentences=sentences,
                events=events,
            )
        )

    return out


def load_export_samples(jsonl_path: str, max_sentence_nodes: int, max_event_nodes: int) -> list[ExportSample]:
    path = Path(jsonl_path)
    docs = read_jsonl(path)
    if not docs:
        return []

    if _looks_like_processed_format(docs[0]):
        return _load_export_records_processed(path, docs, max_sentence_nodes=max_sentence_nodes, max_event_nodes=max_event_nodes)

    mentions_path = _infer_mentions_path(path)
    if mentions_path is None or not mentions_path.exists():
        raise FileNotFoundError(
            'Unsupported dataset format. Expected processed jsonl or a sibling mentions file '
            f'for {path.name}. '
        )
    mentions = read_jsonl(mentions_path)
    return _load_export_records_docs_mentions(path, docs, mentions, max_sentence_nodes=max_sentence_nodes, max_event_nodes=max_event_nodes)


def _round4(x: float) -> float:
    return round(float(x), 4)


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')


def export_test_predictions(
    model: CoDEModel,
    tokenizer: AutoTokenizer,
    test_path: str,
    output_dir: Path,
    lang: str,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype | None,
    eval_batch_size: int,
    doc_max_len: int,
    sent_max_len: int,
    event_max_len: int,
    batch_chunk: int,
    max_sentence_nodes: int,
    max_event_nodes: int,
) -> None:
    export_samples = load_export_samples(test_path, max_sentence_nodes=max_sentence_nodes, max_event_nodes=max_event_nodes)
    predictions_path = output_dir / 'test_doc_predictions.jsonl'
    label_map_path = output_dir / 'label2id.json'
    meta_csv_path = output_dir / 'test_doc_meta.csv'

    write_json(label_map_path, LABEL2ID_5)

    if not export_samples:
        _write_jsonl(predictions_path, [])
        with meta_csv_path.open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['doc_id', 'gold_label', 'gold_label_id', 'language', 'pred_label', 'pred_label_id'])
            writer.writeheader()
        return

    rows: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []

    model.eval()
    with torch.inference_mode():
        batches = [export_samples[i:i + eval_batch_size] for i in range(0, len(export_samples), eval_batch_size)]
        iterator = tqdm(batches, desc='export', leave=False, disable=not _use_live_tqdm())
        for batch_samples in iterator:
            views = [
                make_view(
                    sample=s,
                    augmented=False,
                    del_token='[DEL]',
                    slm_ratio=0.0,
                    dld_ratio=0.0,
                    llr=None,
                )
                for s in batch_samples
            ]

            with _make_autocast(device=device, enabled=amp_enabled, amp_dtype=amp_dtype):
                graphs = encode_batch_views(
                    model=model,
                    tokenizer=tokenizer,
                    views=views,
                    device=device,
                    slm_ratio=0.0,
                    pca=None,
                    pca_sigma=0.0,
                    doc_max_len=doc_max_len,
                    sent_max_len=sent_max_len,
                    event_max_len=event_max_len,
                    batch_chunk=batch_chunk,
                )

                for sample, (node, adj) in zip(batch_samples, graphs):
                    _doc_repr, logits = model(node, adj)
                    logits3 = logits.detach().float().cpu()
                    probs3 = torch.softmax(logits3, dim=-1)
                    pred3_id = int(torch.argmax(logits3).item())
                    pred_label = LABELS_3[pred3_id]
                    pred_label_id = LABEL2ID_5[pred_label]

                    logits_dict = {
                        'CT+': _round4(logits3[0].item()),
                        'CT-': _round4(logits3[1].item()),
                        'PS+': _round4(logits3[2].item()),
                        'PS-': _round4(PAD_LOGIT_VALUE),
                        'Uu': _round4(PAD_LOGIT_VALUE),
                    }
                    probs_dict = {
                        'CT+': _round4(probs3[0].item()),
                        'CT-': _round4(probs3[1].item()),
                        'PS+': _round4(probs3[2].item()),
                        'PS-': 0.0,
                        'Uu': 0.0,
                    }

                    record = {
                        'doc_id': sample.doc_id,
                        'gold_label': sample.label,
                        'gold_label_id': sample.label_id,
                        'language': sample.lang or lang,
                        'pred_label': pred_label,
                        'pred_label_id': pred_label_id,
                        'logits': logits_dict,
                        'probabilities': probs_dict,
                    }
                    rows.append(record)
                    csv_rows.append({
                        'doc_id': sample.doc_id,
                        'gold_label': sample.label,
                        'gold_label_id': sample.label_id,
                        'language': sample.lang or lang,
                        'pred_label': pred_label,
                        'pred_label_id': pred_label_id,
                    })

    _write_jsonl(predictions_path, rows)
    with meta_csv_path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=['doc_id', 'gold_label', 'gold_label_id', 'language', 'pred_label', 'pred_label_id'],
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    print('-' * 80)
    print(f'Exported test predictions: {predictions_path}')
    print(f'Exported label map       : {label_map_path}')
    print(f'Exported test meta       : {meta_csv_path}')


def main() -> None:
    parser = argparse.ArgumentParser(description='CoDE (single fold, GPU-optimized, with prediction export)')
    parser.add_argument('--train', type=str, required=True)
    parser.add_argument('--test', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--lang', choices=['zh', 'en'], required=True)

    parser.add_argument('--device', type=str, default='auto', help='auto, cpu, cuda, cuda:0 ...')
    parser.add_argument('--require_cuda', action='store_true', help='Fail fast if CUDA is not available.')
    parser.add_argument('--amp_dtype', choices=['auto', 'bf16', 'fp16', 'none'], default='auto')
    parser.add_argument('--eval_batch_size', type=int, default=8)

    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--weight_decay', type=float, default=0.0)
    parser.add_argument('--dropout', type=float, default=0.7)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--fp16', action='store_true', help='Backward-compatible flag; equivalent to --amp_dtype fp16 when amp_dtype=auto.')

    parser.add_argument('--max_sentence_nodes', type=int, default=128)
    parser.add_argument('--max_event_nodes', type=int, default=64)
    parser.add_argument('--doc_max_len', type=int, default=512)
    parser.add_argument('--sent_max_len', type=int, default=128)
    parser.add_argument('--event_max_len', type=int, default=32)
    parser.add_argument('--batch_chunk', type=int, default=32)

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

    parser.add_argument('--export_only', action='store_true', help='Skip training, load best_model.pt, and export test predictions only.')
    parser.add_argument('--checkpoint_path', type=str, default='', help='Optional checkpoint path for --export_only. Default: <output_dir>/best_model.pt')

    args = parser.parse_args()

    if args.fp16 and args.amp_dtype == 'auto':
        args.amp_dtype = 'fp16'

    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device, require_cuda=bool(args.require_cuda))
    amp_enabled, amp_dtype, use_grad_scaler, amp_name = configure_runtime(device=device, amp_dtype_arg=args.amp_dtype)
    runtime_info = build_runtime_info(device=device, amp_name=amp_name)
    write_json(out_dir / 'runtime.json', runtime_info)
    print('=' * 80)
    print('Runtime info:')
    for key, value in runtime_info.items():
        print(f'  {key}: {value}')

    bert_name = 'bert-base-chinese' if args.lang == 'zh' else 'bert-base-uncased'
    tokenizer = AutoTokenizer.from_pretrained(bert_name, use_fast=True)

    if args.del_token not in tokenizer.get_vocab():
        tokenizer.add_special_tokens({'additional_special_tokens': [args.del_token]})

    model = CoDEModel(bert_name=bert_name, num_labels=3, dropout=args.dropout)
    model.bert.resize_token_embeddings(len(tokenizer))
    model.to(device)

    if args.export_only:
        checkpoint_path = Path(args.checkpoint_path) if args.checkpoint_path else (out_dir / 'best_model.pt')
        if not checkpoint_path.exists():
            raise FileNotFoundError(f'Checkpoint not found for --export_only: {checkpoint_path}')
        state = torch.load(checkpoint_path, map_location='cpu')
        model.load_state_dict(state)
        model.to(device)
        export_test_predictions(
            model=model,
            tokenizer=tokenizer,
            test_path=args.test,
            output_dir=out_dir,
            lang=args.lang,
            device=device,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            eval_batch_size=args.eval_batch_size,
            doc_max_len=args.doc_max_len,
            sent_max_len=args.sent_max_len,
            event_max_len=args.event_max_len,
            batch_chunk=args.batch_chunk,
            max_sentence_nodes=args.max_sentence_nodes,
            max_event_nodes=args.max_event_nodes,
        )
        return

    train_ds = DLEF3Dataset(args.train, max_sentence_nodes=args.max_sentence_nodes, max_event_nodes=args.max_event_nodes)
    test_ds = DLEF3Dataset(args.test, max_sentence_nodes=args.max_sentence_nodes, max_event_nodes=args.max_event_nodes)

    llr = None
    if args.use_llr:
        llr = OpenHowNetSynonymReplacer(top_k=args.llr_top_k, language='zh' if args.lang == 'zh' else 'en')
        if not getattr(llr, 'enabled', True):
            print('[WARN] OpenHowNet is not ready; LLR is disabled for this run.')

    pca = None
    if args.use_pca_jitter:
        pca_path = out_dir / 'pca_stats.pt'
        if pca_path.exists():
            obj = torch.load(pca_path, map_location='cpu')
            pca = PCAStats(eigvec=obj['eigvec'], eigval=obj['eigval'])
        else:
            pca = compute_pca_from_train(
                model=model,
                tokenizer=tokenizer,
                train_ds=train_ds,
                device=device,
                sample_k=args.pca_sample_k,
                doc_max_len=args.doc_max_len,
                batch_chunk=args.batch_chunk,
            )
            torch.save({'eigvec': pca.eigvec, 'eigval': pca.eigval}, pca_path)

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = _make_grad_scaler(use_grad_scaler=use_grad_scaler)

    train_log: list[dict[str, Any]] = []
    best_macro = -1.0

    live_tqdm = _use_live_tqdm()

    for epoch in range(1, args.epochs + 1):
        model.train()
        idx = torch.randperm(len(train_ds)).tolist()
        batches = [idx[i:i + args.batch_size] for i in range(0, len(idx), args.batch_size)]

        total = 0.0
        total_cls = 0.0
        total_ctr = 0.0

        if live_tqdm:
            iterator = tqdm(batches, total=len(batches), desc=f'train ep{epoch}', leave=False)
        else:
            iterator = batches

        for step_id, batch_ids in enumerate(iterator, start=1):
            samples = [train_ds[i] for i in batch_ids]
            orig_views = [
                make_view(
                    sample=s,
                    augmented=False,
                    del_token=args.del_token,
                    slm_ratio=0.0,
                    dld_ratio=0.0,
                    llr=None,
                )
                for s in samples
            ]
            aug_views = [
                make_view(
                    sample=s,
                    augmented=True,
                    del_token=args.del_token,
                    slm_ratio=args.slm_ratio,
                    dld_ratio=args.dld_ratio,
                    llr=llr,
                )
                for s in samples
            ]

            optim.zero_grad(set_to_none=True)

            with _make_autocast(device=device, enabled=amp_enabled, amp_dtype=amp_dtype):
                graphs1 = encode_batch_views(
                    model=model,
                    tokenizer=tokenizer,
                    views=orig_views,
                    device=device,
                    slm_ratio=0.0,
                    pca=None,
                    pca_sigma=0.0,
                    doc_max_len=args.doc_max_len,
                    sent_max_len=args.sent_max_len,
                    event_max_len=args.event_max_len,
                    batch_chunk=args.batch_chunk,
                )
                graphs2 = encode_batch_views(
                    model=model,
                    tokenizer=tokenizer,
                    views=aug_views,
                    device=device,
                    slm_ratio=args.slm_ratio,
                    pca=pca,
                    pca_sigma=args.pca_sigma,
                    doc_max_len=args.doc_max_len,
                    sent_max_len=args.sent_max_len,
                    event_max_len=args.event_max_len,
                    batch_chunk=args.batch_chunk,
                )

                doc1_list: list[torch.Tensor] = []
                doc2_list: list[torch.Tensor] = []
                logits_list: list[torch.Tensor] = []

                for (node1, adj1), (node2, adj2) in zip(graphs1, graphs2):
                    d1, logits = model(node1, adj1)
                    d2, _ = model(node2, adj2)
                    doc1_list.append(d1)
                    doc2_list.append(d2)
                    logits_list.append(logits)

                doc1 = torch.stack(doc1_list, dim=0)
                doc2 = torch.stack(doc2_list, dim=0)
                logits = torch.stack(logits_list, dim=0)
                y = torch.tensor([s.label_id for s in samples], device=device)

                loss_cls = F.cross_entropy(logits, y)
                z1 = model.project(doc1)
                z2 = model.project(doc2)
                loss_ctr = info_nce(z1, z2, tau=args.tau)
                loss = loss_cls + args.alpha * loss_ctr

            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()

            total += float(loss.item())
            total_cls += float(loss_cls.item())
            total_ctr += float(loss_ctr.item())
            denom = max(1, step_id)
            if live_tqdm:
                iterator.set_postfix({'loss': total / denom, 'cls': total_cls / denom, 'ctr': total_ctr / denom})

        if not live_tqdm:
            _print_epoch_progress(
                epoch=epoch,
                num_batches=len(batches),
                avg_loss=total / max(1, len(batches)),
                avg_cls=total_cls / max(1, len(batches)),
                avg_ctr=total_ctr / max(1, len(batches)),
            )

        metrics, report = evaluate(
            model=model,
            tokenizer=tokenizer,
            ds=test_ds,
            device=device,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            eval_batch_size=args.eval_batch_size,
            doc_max_len=args.doc_max_len,
            sent_max_len=args.sent_max_len,
            event_max_len=args.event_max_len,
            batch_chunk=args.batch_chunk,
        )

        rec = {
            'epoch': epoch,
            'train_loss': total / max(1, len(batches)),
            'train_loss_cls': total_cls / max(1, len(batches)),
            'train_loss_ctr': total_ctr / max(1, len(batches)),
            **metrics,
        }
        train_log.append(rec)
        write_json(out_dir / 'train_log.json', train_log)

        if metrics['macro_f1'] > best_macro:
            best_macro = metrics['macro_f1']
            torch.save(model.state_dict(), out_dir / 'best_model.pt')
            (out_dir / 'best_report.txt').write_text(report, encoding='utf-8')
            write_json(out_dir / 'best_scores.json', metrics)

        print('=' * 80)
        print(f"Epoch {epoch} | micro_f1={metrics['micro_f1']:.4f} macro_f1={metrics['macro_f1']:.4f}")
        print(report)

    best_model_path = out_dir / 'best_model.pt'
    if not best_model_path.exists():
        raise FileNotFoundError(f'Expected best_model.pt not found: {best_model_path}')

    state = torch.load(best_model_path, map_location='cpu')
    model.load_state_dict(state)
    model.to(device)

    export_test_predictions(
        model=model,
        tokenizer=tokenizer,
        test_path=args.test,
        output_dir=out_dir,
        lang=args.lang,
        device=device,
        amp_enabled=amp_enabled,
        amp_dtype=amp_dtype,
        eval_batch_size=args.eval_batch_size,
        doc_max_len=args.doc_max_len,
        sent_max_len=args.sent_max_len,
        event_max_len=args.event_max_len,
        batch_chunk=args.batch_chunk,
        max_sentence_nodes=args.max_sentence_nodes,
        max_event_nodes=args.max_event_nodes,
    )


if __name__ == '__main__':
    main()
