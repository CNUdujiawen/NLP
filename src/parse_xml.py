
import argparse
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path


PUNCT_ONLY_RE = re.compile(
    r"^[\s\.\,\!\?\;\:\-\—\(\)\[\]\{\}\"'“”‘’。、，。！？；：（）《》<>…·]*$"
)


def normalize_piece(text: str) -> str:
    if not text:
        return ""
    return text.replace("\r", " ").replace("\n", " ").replace("\t", " ")


def clean_sentence(raw_text: str):
    text = normalize_piece(raw_text)
    paragraph_end = "-EOP-" in text
    text = text.replace("-EOP-", " ")
    text = re.sub(r"\s+", " ", text).strip()

    if PUNCT_ONLY_RE.fullmatch(text or ""):
        text = ""

    return text, paragraph_end


def infer_lang(file_name: str) -> str:
    lower_name = file_name.lower()
    if "chinese" in lower_name or "zh" in lower_name:
        return "zh"
    if "english" in lower_name or "en" in lower_name:
        return "en"
    return "unknown"


def parse_sentence(sentence_elem, paragraph_idx: int):
    sentence_id = sentence_elem.attrib.get("id", "")
    raw_text = "".join(sentence_elem.itertext())
    clean_text, paragraph_end = clean_sentence(raw_text)

    sentence_events = []
    for event_elem in sentence_elem.findall("./event"):
        event_text, _ = clean_sentence("".join(event_elem.itertext()))
        sentence_events.append(
            {
                "event_id": event_elem.attrib.get("id", ""),
                "sentence_id": sentence_id,
                "event_text": event_text,
                "sentence_level_label": event_elem.attrib.get("sentence_level_value", ""),
            }
        )

    sentence_record = {
        "sentence_id": sentence_id,
        "text": clean_text,
        "paragraph_id": paragraph_idx,
        "paragraph_end": paragraph_end,
        "is_content": bool(clean_text),
        "num_events": len(sentence_events),
    }

    return sentence_record, sentence_events


def parse_xml_file(xml_path: Path):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    language = infer_lang(xml_path.name)
    documents = []
    label_counter = Counter()
    sentence_count = 0
    content_sentence_count = 0
    event_count = 0

    for doc_elem in root.findall(".//document"):
        doc_id = doc_elem.attrib.get("id", "")
        doc_label = doc_elem.attrib.get("document_level_value", "")
        label_counter[doc_label] += 1

        paragraph_idx = 0
        sentences = []
        events = []
        content_texts = []

        for sent_elem in doc_elem.findall("./sentence"):
            sentence_record, sentence_events = parse_sentence(sent_elem, paragraph_idx)
            sentences.append(sentence_record)
            events.extend(sentence_events)

            if sentence_record["is_content"]:
                content_texts.append(sentence_record["text"])
                content_sentence_count += 1

            if sentence_record["paragraph_end"]:
                paragraph_idx += 1

        sentence_count += len(sentences)
        event_count += len(events)

        documents.append(
            {
                "doc_id": doc_id,
                "doc_label": doc_label,
                "lang": language,
                "text": "\n".join(content_texts),
                "sentences": sentences,
                "events": events,
                "num_sentences": len(sentences),
                "num_content_sentences": sum(s["is_content"] for s in sentences),
                "num_events": len(events),
            }
        )

    summary = {
        "source_file": xml_path.name,
        "language": language,
        "num_documents": len(documents),
        "label_distribution": dict(label_counter),
        "num_sentences": sentence_count,
        "num_content_sentences": content_sentence_count,
        "num_events": event_count,
        "avg_sentences_per_doc": round(sentence_count / max(len(documents), 1), 4),
        "avg_content_sentences_per_doc": round(content_sentence_count / max(len(documents), 1), 4),
        "avg_events_per_doc": round(event_count / max(len(documents), 1), 4),
    }

    return documents, summary


def save_jsonl(records, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Parse DLEF XML files into JSONL.")
    parser.add_argument("--input_dir", type=str, default="data/raw", help="Directory containing XML files.")
    parser.add_argument("--output_dir", type=str, default="data/processed", help="Directory to save JSONL and stats.")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    xml_files = sorted(input_dir.glob("*.xml"))
    if not xml_files:
        raise FileNotFoundError(f"No XML files found in: {input_dir}")

    all_summaries = []

    for xml_file in xml_files:
        documents, summary = parse_xml_file(xml_file)

        jsonl_path = output_dir / f"{xml_file.stem}.jsonl"
        stats_path = output_dir / f"{xml_file.stem}_stats.json"

        save_jsonl(documents, jsonl_path)

        with stats_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        all_summaries.append(summary)

        print("=" * 80)
        print(f"Parsed: {xml_file.name}")
        print(f"Saved JSONL: {jsonl_path}")
        print(f"Saved stats: {stats_path}")
        print(json.dumps(summary, ensure_ascii=False, indent=2))

    combined_stats_path = output_dir / "all_stats.json"
    with combined_stats_path.open("w", encoding="utf-8") as f:
        json.dump(all_summaries, f, ensure_ascii=False, indent=2)

    print("=" * 80)
    print(f"Saved combined stats: {combined_stats_path}")


if __name__ == "__main__":
    main()
