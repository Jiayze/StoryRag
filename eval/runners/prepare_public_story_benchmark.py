"""把公开故事QA准备到隔离目录；只处理本地数据，不建库、不调用模型。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import statistics
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval" / "runners"))
from import_clongeval import CONTEXT_PREFIX, normalize_text

OUT = ROOT / "eval/experiments/public_story_benchmark"
PREPARED = ROOT / "eval/datasets/storyrag_public_benchmarks"
BUCKETS = ("small", "medium", "large")


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def all_occurrences(text, evidence):
    """重复证据保留所有替代位置，不能静默选择第一次出现。"""
    if not evidence:
        return []
    found, cursor = [], 0
    while (position := text.find(evidence, cursor)) >= 0:
        found.append({"char_start": position, "char_end": position + len(evidence)})
        cursor = position + 1
    return found


def prepare_clongeval_records(rows_by_bucket):
    documents, questions, seen_ids = {}, [], set()
    for bucket in BUCKETS:
        for row in rows_by_bucket.get(bucket, []):
            record_id = row.get("id")
            if not isinstance(record_id, str) or not record_id.strip() or record_id in seen_ids:
                raise ValueError("CLongEval的官方题目ID为空或重复")
            seen_ids.add(record_id)
            if any(not isinstance(row.get(key), str) or not row[key].strip() for key in
                   ("context", "query", "answer", "refered_chunk")):
                raise ValueError(f"题目字段缺失或为空: {record_id}")
            text, evidence = row["context"], row["refered_chunk"]
            if text.startswith(CONTEXT_PREFIX):
                text = text[len(CONTEXT_PREFIX):]
                if evidence.startswith(CONTEXT_PREFIX):
                    evidence = evidence[len(CONTEXT_PREFIX):]
            text, evidence = normalize_text(text), normalize_text(evidence)
            story_id = "ce_story_" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]
            if story_id not in documents:
                if normalize_text(text) != text:
                    raise ValueError("正文归一化不幂等，无法保证gold坐标")
                documents[story_id] = {"story_id": story_id, "text": text, "length_buckets": []}
            if bucket not in documents[story_id]["length_buckets"]:
                documents[story_id]["length_buckets"].append(bucket)
            spans = all_occurrences(text, evidence)
            questions.append({"id": "clongeval-" + record_id, "source_record_id": record_id,
                "question": row["query"], "gold_answer": row["answer"], "gold_answers": [row["answer"]],
                "question_type": "detail", "question_type_source": "未提供官方题型，保留通用类型",
                "gold_chunk_id": None, "gold_chunk_ids": None, "chapter": "", "volume": "",
                "story_id": story_id, "doc_name": story_id + ".txt", "language": "zh",
                "length_bucket": bucket, "split": "unassigned", "gold_evidence": evidence,
                "gold_evidence_spans": spans, "gold_evidence_sets": [[span] for span in spans],
                "gold_evidence_policy": "任一完整原文出现位置足够，重复位置不是必须同时召回的多跳证据",
                "evidence_location_status": "missing" if not spans else "unique" if len(spans) == 1 else "multiple",
                "gold_char_start": spans[0]["char_start"] if len(spans) == 1 else None,
                "gold_char_end": spans[0]["char_end"] if len(spans) == 1 else None,
                "source_lengths": {k: row[k] for k in ("chatglm_length", "qwen_length", "internlm2_length") if k in row}})
    return documents, questions


def summarize(documents, questions):
    grouped = defaultdict(list)
    for q in questions:
        grouped[q["length_bucket"]].append(q)
    duplicates = defaultdict(list)
    for q in questions:
        duplicates[(q["story_id"], normalize_text(q["question"]))].append(q["id"])
    result = {"questions": len(questions), "unique_contexts": len(documents),
        "evidence_location_status": dict(Counter(q["evidence_location_status"] for q in questions)),
        "questions_with_located_evidence": sum(bool(q["gold_evidence_spans"]) for q in questions),
        "unique_context_chars": sum(len(d["text"]) for d in documents.values()),
        "duplicate_question_groups": [ids for ids in duplicates.values() if len(ids) > 1],
        "cross_bucket_exact_contexts": [d["story_id"] for d in documents.values() if len(d["length_buckets"]) > 1],
        "by_bucket": {}}
    for bucket, rows in grouped.items():
        ids = {q["story_id"] for q in rows}
        lengths = [len(documents[cid]["text"]) for cid in ids]
        evidence_lengths = [len(q["gold_evidence"]) for q in rows]
        result["by_bucket"][bucket] = {"questions": len(rows), "unique_contexts": len(ids),
            "context_chars_min": min(lengths), "context_chars_max": max(lengths),
            "context_chars_median": statistics.median(lengths),
            "evidence_chars_median": statistics.median(evidence_lengths),
            "evidence_chars_max": max(evidence_lengths)}
    return result


def prepare_clongeval():
    manifest = json.loads((OUT / "upstream_manifest.json").read_text(encoding="utf-8"))
    expected = {item["rfilename"]: item for item in manifest["siblings"]}
    rows_by_bucket, files = {}, []
    for bucket in BUCKETS:
        filename = f"1-1_long_story_qa/{bucket}.jsonl"
        path = ROOT / "eval/datasets/CLongEval" / filename
        actual = sha256(path)
        if actual != expected[filename]["lfs"]["sha256"] or path.stat().st_size != expected[filename]["size"]:
            raise ValueError(f"官方固定版本文件校验失败: {filename}")
        rows_by_bucket[bucket] = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        files.append({"path": str(path.relative_to(ROOT)), "sha256": actual, "bytes": path.stat().st_size})
    documents, questions = prepare_clongeval_records(rows_by_bucket)
    directory = PREPARED / "clongeval"
    corpus = "CLongEval-LStQA-full"
    doc_dir = directory / "docs" / corpus
    doc_dir.mkdir(parents=True, exist_ok=True)
    for document in documents.values():
        path = doc_dir / (document["story_id"] + ".txt")
        if path.exists() and path.read_text(encoding="utf-8") != document["text"]:
            raise ValueError("已存在的公开正文与本次内容不一致，不覆盖")
        path.write_text(document["text"], encoding="utf-8")
    question_path = directory / "questions" / (corpus + ".json")
    write_json(question_path, {"corpus": corpus, "dataset": "CLongEval-LStQA", "upstream_revision": manifest["sha"],
                               "gold_span_coordinate_system": "归一化后的独立正文文件字符坐标", "questions": questions})
    summary = summarize(documents, questions)
    summary.update(dataset="CLongEval-LStQA", upstream_revision=manifest["sha"], source_files=files,
                   prepared_doc_dir=str(doc_dir.relative_to(ROOT)), prepared_questions=str(question_path.relative_to(ROOT)),
                   prepared_questions_sha256=sha256(question_path), new_model_api_calls=0,
                   evaluation_status="已准备全文、题目及gold坐标；尚未建向量库或测模型效果",
                   split_policy="small/medium/large是长度档，不是train/validation/test；按故事/来源分组的切分之后单独冻结",
                   context_identity_note="200个不同context不等于200本独立小说；源数据未提供书名/书籍ID")
    write_json(OUT / "clongeval_preparation.json", summary)
    write_json(directory / "documents.json", [{k: v for k, v in d.items() if k != "text"} for d in documents.values()])
    print(summary, flush=True)


def prepare_fairytale_records(stories):
    """使用官方段落顺序及cor_section，不从答案字符串猜测证据位置。"""
    documents, questions = {}, []
    for split, name, sections, rows in stories:
        pieces, positions, cursor = [], defaultdict(list), 0
        for section in sections:
            key = section["section"].strip()
            text = normalize_text(section["text"])
            if not key or not text:
                raise ValueError("故事段落编号为空，或正文归一化后为空")
            if pieces:
                cursor += 2
            positions[key].append({"section_id": key, "char_start": cursor, "char_end": cursor + len(text)})
            pieces.append(text)
            cursor += len(text)
        text = "\n\n".join(pieces)
        if not text or normalize_text(text) != text:
            raise ValueError("FairytaleQA正文归一化不幂等")
        story_id = "ft_story_" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]
        document = documents.setdefault(story_id, {"story_id": story_id, "text": text, "splits": [], "source_stories": []})
        if split not in document["splits"]:
            document["splits"].append(split)
        document["source_stories"].append(name)
        for index, row in enumerate(rows, 1):
            if not row.get("question", "").strip() or not row.get("answer1", "").strip():
                raise ValueError("FairytaleQA缺少问题或主答案")
            section_ids = list(dict.fromkeys(value.strip() for value in row["cor_section"].split(",") if value.strip()))
            if not section_ids or any(value not in positions for value in section_ids):
                raise ValueError("相关证据段落编号缺失，不能猜测gold")
            spans = [span for value in section_ids for span in positions[value]]
            ambiguous = [value for value in section_ids if len(positions[value]) > 1]
            # 按官方split评分：训练用answer1，验证/测试另有answer4；其余列留在原始下载。
            reference_fields = ("answer1",) if split == "train" else ("answer1", "answer4")
            answers = list(dict.fromkeys(row[key] for key in reference_fields if row.get(key, "").strip()))
            questions.append({"id": f"fairytale-{split}-{name}-{index:03d}", "source_record_id": row["question_id"],
                "source_story": name, "question": row["question"], "gold_answer": answers[0], "gold_answers": answers,
                "story_id": story_id, "doc_name": story_id + ".txt", "language": "en", "split": split,
                "question_type": "detail", "question_type_source": "官方叙事类型另存narrative_attributes，未强行映射",
                "narrative_attributes": {key: row.get(key, "") for key in
                                         ("local-or-sum", "attribute1", "attribute2", "ex-or-im1", "ex-or-im2")},
                "gold_chunk_id": None, "gold_chunk_ids": None, "chapter": "", "volume": "",
                "gold_evidence_spans": spans, "gold_evidence_sets": [] if ambiguous else [spans],
                "gold_evidence_policy": "官方cor_section相关段落组；多段属于同一参考组，不是替代出现位置",
                "ambiguous_section_ids": ambiguous,
                "evidence_location_status": "ambiguous_section_id" if ambiguous else "mapped_sections",
                "gold_char_start": None, "gold_char_end": None})
    return documents, questions


def prepare_fairytale():
    manifest = json.loads((OUT / "fairytale_source_manifest.json").read_text(encoding="utf-8"))
    archive_path = ROOT / manifest["archive_path"]
    if sha256(archive_path) != manifest["archive_sha256"]:
        raise ValueError("FairytaleQA官方固定版本文件校验失败")
    stories = []
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        for path in sorted(names):
            if "/data-by-train-split/questions/" not in path or not path.endswith("-questions.csv"):
                continue
            split = path.split("/questions/", 1)[1].split("/", 1)[0]
            if split not in ("train", "val", "test"):
                continue
            story_name = Path(path).name.removesuffix("-questions.csv")
            source = path.replace("/questions/", "/section-stories/").removesuffix("-questions.csv") + "-story.csv"
            rows = list(csv.DictReader(io.StringIO(archive.read(path).decode("utf-8-sig"))))
            sections = list(csv.DictReader(io.StringIO(archive.read(source).decode("utf-8-sig"))))
            stories.append((split, story_name, sections, rows))
    documents, questions = prepare_fairytale_records(stories)
    corpus, directory = "FairytaleQA-full", PREPARED / "fairytale"
    doc_dir = directory / "docs" / corpus
    doc_dir.mkdir(parents=True, exist_ok=True)
    for document in documents.values():
        path = doc_dir / (document["story_id"] + ".txt")
        if path.exists() and path.read_text(encoding="utf-8") != document["text"]:
            raise ValueError("已有故事正文不一致，不覆盖")
        path.write_text(document["text"], encoding="utf-8")
    question_path = directory / "questions" / (corpus + ".json")
    write_json(question_path, {"corpus": corpus, "dataset": "FairytaleQA", "upstream_revision": manifest["repository_commit"],
                               "gold_span_coordinate_system": "归一化后的独立正文文件字符坐标", "questions": questions})
    duplicates = defaultdict(list)
    for q in questions:
        duplicates[(q["story_id"], normalize_text(q["question"]))].append(q["id"])
    lengths = [len(d["text"]) for d in documents.values()]
    summary = {"dataset": "FairytaleQA", "upstream_revision": manifest["repository_commit"],
        "questions": len(questions), "unique_contexts": len(documents), "context_chars_min": min(lengths),
        "context_chars_max": max(lengths), "context_chars_median": statistics.median(lengths),
        "unique_context_chars": sum(lengths), "questions_with_mapped_sections": sum(bool(q["gold_evidence_sets"]) for q in questions),
        "evidence_location_status": dict(Counter(q["evidence_location_status"] for q in questions)),
        "ambiguous_section_questions": [q["id"] for q in questions if q["ambiguous_section_ids"]],
        "by_split": {split: {"questions": sum(q["split"] == split for q in questions),
                             "unique_contexts": sum(split in d["splits"] for d in documents.values())}
                     for split in ("train", "val", "test")},
        "duplicate_question_groups": [ids for ids in duplicates.values() if len(ids) > 1],
        "cross_split_exact_contexts": [d["story_id"] for d in documents.values() if len(d["splits"]) > 1],
        "prepared_doc_dir": str(doc_dir.relative_to(ROOT)), "prepared_questions": str(question_path.relative_to(ROOT)),
        "prepared_questions_sha256": sha256(question_path), "new_model_api_calls": 0,
        "evaluation_status": "已准备全文、题目、官方split及段落gold；尚未建向量库或测模型效果"}
    write_json(OUT / "fairytale_preparation.json", summary)
    write_json(directory / "documents.json", [{k: v for k, v in d.items() if k != "text"} for d in documents.values()])
    print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("clongeval", "fairytale"), default="clongeval")
    args = parser.parse_args()
    {"clongeval": prepare_clongeval, "fairytale": prepare_fairytale}[args.dataset]()


if __name__ == "__main__":
    main()
