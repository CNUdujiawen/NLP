from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from torch.utils.data import Dataset

from code45.utils.io import read_jsonl

LABELS_3 = ['CT+', 'CT-', 'PS+']
LABEL2ID_3 = {l: i for i, l in enumerate(LABELS_3)}


@dataclass
class DocSample:
    doc_id: str
    label: str
    label_id: int
    lang: str
    text: str
    sentences: list[dict[str, Any]]
    events: list[dict[str, Any]]


class DLEF3Dataset(Dataset):
    """Compatible with two on-disk formats.

    Supported input formats:
    1. Processed format used by the original Plan-B scaffold:
       - one jsonl file with nested sentence/event objects.
    2. Current fold data format provided by the user:
       - *_docs.jsonl + sibling *_mentions.jsonl.

    Only CT+/CT-/PS+ are kept, matching the paper's Table-3-style evaluation.
    """

    def __init__(self, jsonl_path: str, max_sentence_nodes: int = 128, max_event_nodes: int = 64):
        self.path = Path(jsonl_path)
        self.max_sentence_nodes = max_sentence_nodes
        self.max_event_nodes = max_event_nodes
        self.records = self._load_records(self.path)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> DocSample:
        r = self.records[idx]
        return DocSample(
            doc_id=r['doc_id'],
            label=r['label'],
            label_id=r['label_id'],
            lang=r['lang'],
            text=r['text'],
            sentences=r['sentences'],
            events=r['events'],
        )

    def _load_records(self, path: Path) -> list[dict[str, Any]]:
        docs = read_jsonl(path)
        if not docs:
            return []

        if self._looks_like_processed_format(docs[0]):
            return self._load_processed_records(docs)

        mentions_path = self._infer_mentions_path(path)
        if mentions_path is None or not mentions_path.exists():
            raise FileNotFoundError(
                'Unsupported dataset format. Expected either processed train/test jsonl '
                f'or a sibling mentions file for {path.name}.'
            )
        mentions = read_jsonl(mentions_path)
        return self._load_docs_mentions_records(docs=docs, mentions=mentions, default_lang=self._infer_lang(path))

    @staticmethod
    def _looks_like_processed_format(record: dict[str, Any]) -> bool:
        sentences = record.get('sentences', [])
        if sentences and isinstance(sentences, list) and isinstance(sentences[0], dict):
            return True
        if 'events' in record and isinstance(record.get('events'), list):
            return True
        return False

    def _load_processed_records(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for r in records:
            label = r.get('doc_label')
            if label not in LABEL2ID_3:
                continue

            lang = r.get('lang') or r.get('language') or self._infer_lang(self.path)
            sentences_all = r.get('sentences', [])
            content_sentences = [s for s in sentences_all if s.get('is_content', True)]
            content_sentences = content_sentences[: self.max_sentence_nodes]

            kept_sentence_ids = {s.get('sentence_id') for s in content_sentences}
            events_all = r.get('events', [])
            events = [e for e in events_all if e.get('sentence_id') in kept_sentence_ids]
            events = events[: self.max_event_nodes]

            text = "\n".join([(s.get('text') or '').strip() for s in content_sentences if (s.get('text') or '').strip()])

            out.append({
                'doc_id': str(r['doc_id']),
                'label': label,
                'label_id': LABEL2ID_3[label],
                'lang': str(lang),
                'text': text,
                'sentences': content_sentences,
                'events': events,
            })
        return out

    def _load_docs_mentions_records(self, docs: list[dict[str, Any]], mentions: list[dict[str, Any]], default_lang: str) -> list[dict[str, Any]]:
        mentions_by_doc: dict[str, list[dict[str, Any]]] = {}
        for m in mentions:
            doc_id = str(m.get('doc_id', ''))
            if not doc_id:
                continue
            mentions_by_doc.setdefault(doc_id, []).append(m)

        # Stable ordering of mentions within a document
        for doc_id in mentions_by_doc:
            mentions_by_doc[doc_id].sort(
                key=lambda x: (
                    int(x.get('sentence_index', 10**9)),
                    int(x.get('event_index_in_sentence', 10**9)),
                    int(x.get('event_start', 10**9)),
                    str(x.get('event_id', '')),
                )
            )

        out: list[dict[str, Any]] = []
        for d in docs:
            label = d.get('doc_label')
            if label not in LABEL2ID_3:
                continue

            doc_id = str(d['doc_id'])
            lang = str(d.get('language') or d.get('lang') or default_lang or 'unknown')

            sentence_texts = d.get('sentences') or []
            sentence_ids = d.get('sentence_ids') or [f'{doc_id}_s{i}' for i in range(len(sentence_texts))]
            if len(sentence_ids) != len(sentence_texts):
                # Defensive fallback: align by min length, then synthesize any missing ids.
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
            sentences = sentences[: self.max_sentence_nodes]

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
            events = events[: self.max_event_nodes]

            if not sentences:
                continue

            text = "\n".join(s['text'] for s in sentences)
            out.append({
                'doc_id': doc_id,
                'label': label,
                'label_id': LABEL2ID_3[label],
                'lang': lang,
                'text': text,
                'sentences': sentences,
                'events': events,
            })

        return out

    @staticmethod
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
            candidate = path.with_name(name.replace('docs', 'mentions'))
            return candidate
        return None

    @staticmethod
    def _infer_lang(path: Path) -> str:
        parts = {p.lower() for p in path.parts}
        if 'zh' in parts or 'dlef_v1_zh' in parts:
            return 'zh'
        if 'en' in parts or 'dlef_v1_en' in parts:
            return 'en'
        return 'unknown'
