"""读取本地 BGE 对照结果，补充逐字证据覆盖和逐题排名诊断，不运行模型。"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from preprocessing.schema import ChapterArtifact, ChunkArtifact
from retrieval.late_chunking import LateChunkingEmbeddings

K_VALUES = (1, 3, 10, 56)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate_corpus_result(summary: dict, corpus_result: dict) -> None:
    """汇总逐阶段落盘时，禁止混用上一轮遗留的单书结果。"""
    corpus = corpus_result["corpus"]
    methods = corpus_result["methods"]
    if set(methods) != set(summary["methods"]):
        raise ValueError(f"{corpus} 的方法集合与 summary 不一致，请等待完整评测结束后再生成报告。")
    for method, result in methods.items():
        rows = summary["methods"][method]["questions"]
        if any(not isinstance(row.get("corpus_name"), str) for row in rows):
            raise ValueError(f"{method} 缺少独立 corpus_name 字段，请等待完整评测结束后再生成报告。")
        expected = [row for row in rows if row["corpus_name"] == corpus]
        if not expected:
            raise ValueError(f"{corpus}/{method} 分书题目为空，请等待完整评测结束后再生成报告。")
        if result["questions"] != expected:
            raise ValueError(f"{corpus}/{method} 的逐题结果与 summary 不一致，请等待完整评测结束后再生成报告。")


def locate_quote(chapter: ChapterArtifact, evidence: dict) -> dict:
    """先核实冻结坐标，再接受唯一原文匹配；仅空白、标点差异允许回退。"""
    quote = evidence["quote"]
    start = evidence.get("char_start", -1) - chapter.char_start
    end = evidence.get("char_end", -1) - chapter.char_start
    if 0 <= start < end <= len(chapter.text) and chapter.text[start:end] == quote:
        return {"chapter_id": chapter.chapter_id, "start": start, "end": end, "mapping": "verified_coordinate"}
    for mode in ("exact", "whitespace", "whitespace_punctuation"):
        def keep(char):
            return mode == "exact" or (
                    not char.isspace() and (mode != "whitespace_punctuation" or not unicodedata.category(char).startswith("P"))
                )
        positions = [i for i, char in enumerate(chapter.text) if keep(char)]
        source = "".join(chapter.text[i] for i in positions)
        needle = "".join(char for char in quote if keep(char))
        offset = source.find(needle) if needle else -1
        if offset >= 0 and source.find(needle, offset + 1) < 0:
            return {"chapter_id": chapter.chapter_id, "start": positions[offset],
                    "end": positions[offset + len(needle) - 1] + 1, "mapping": mode}
    raise ValueError(f"引用无法在章节唯一定位：{chapter.chapter_id}：{quote[:60]}")


def load_evidence(corpus: str, annotations: list[dict]) -> tuple[dict, dict, Counter]:
    """只读取已有产物；chunk 范围使用与正式 late 编码完全相同的恢复算法。"""
    directory = ROOT / "processed" / "corpora" / corpus.rstrip("!")
    chapters = {row["chapter_id"]: ChapterArtifact(**row) for row in (
        json.loads(line) for line in (directory / "chapters.jsonl").read_text(encoding="utf-8").splitlines() if line
    )}
    members = defaultdict(list)
    for line in (directory / "chunks.jsonl").read_text(encoding="utf-8").splitlines():
        if line:
            chunk = ChunkArtifact(**json.loads(line))
            if not chunk.metadata.get("is_synthetic_role_index") and chunk.chapter_index >= 0:
                members[chunk.chapter_id].append(chunk)
    spans = {}
    for chapter_id, chunks in members.items():
        restored = LateChunkingEmbeddings._chunk_char_spans(chapters[chapter_id], chunks)
        for chunk, (start, end) in zip(chunks, restored, strict=True):
            spans[chunk.chunk_id] = {"chapter_id": chapter_id, "start": start, "end": end}
    evidence_by_question, mapping_counts = {}, Counter()
    for annotation in annotations:
        if annotation["corpus"] != corpus:
            continue
        groups = []
        for group in annotation["evidence_sets"]:
            mapped = [locate_quote(chapters[item["chapter_id"]], item) for item in group["evidence"]]
            mapping_counts.update(item["mapping"] for item in mapped)
            groups.append(mapped)
        evidence_by_question[annotation["id"]] = annotation | {"mapped_groups": groups}
    return evidence_by_question, spans, mapping_counts


def evidence_coverage(groups: list[list[dict]], spans: dict, ids: list[str]) -> float:
    """同一组的每条引用都需覆盖；不同组是允许的完整替代证据。"""
    selected = [spans[cid] for cid in set(ids) if cid in spans]
    coverages = []
    for group in groups:
        covered, total = 0, 0
        for evidence in group:
            start, end = evidence["start"], evidence["end"]
            total += end - start
            intervals = sorted((max(start, span["start"]), min(end, span["end"])) for span in selected
                               if span["chapter_id"] == evidence["chapter_id"]
                               and span["start"] < end and span["end"] > start)
            cursor = start
            for left, right in intervals:
                covered += max(0, right - max(left, cursor))
                cursor = max(cursor, right)
        coverages.append(covered / total)
    return max(coverages)


def aggregate(records: list[dict]) -> dict:
    count = len(records)
    result = {"n": count}
    if not count:
        return result
    for k in K_VALUES:
        result[f"full_evidence_r{k}"] = 100 * sum(row["coverage"][str(k)] >= 1 - 1e-12 for row in records) / count
        result[f"any_evidence_r{k}"] = 100 * sum(row["coverage"][str(k)] > 0 for row in records) / count
        result[f"legacy_r{k}"] = 100 * sum(0 < row["legacy_rank"] <= k for row in records) / count
    result["full_evidence_mrr10"] = statistics.mean(
        1 / row["full_evidence_rank"] if 0 < row["full_evidence_rank"] <= 10 else 0 for row in records
    )
    result["legacy_mrr10"] = statistics.mean(
        1 / row["legacy_rank"] if 0 < row["legacy_rank"] <= 10 else 0 for row in records
    )
    result["legacy_miss_but_full_evidence_hit10"] = sum(
        row["coverage"]["10"] >= 1 - 1e-12 and not 0 < row["legacy_rank"] <= 10 for row in records
    )
    result["legacy_hit_but_incomplete_evidence10"] = sum(
        0 < row["legacy_rank"] <= 10 and row["coverage"]["10"] < 1 - 1e-12 for row in records
    )
    return result


def analyze_corpus(data: dict, annotations: list[dict]) -> dict:
    corpus = data["corpus"]
    evidence, spans, mappings = load_evidence(corpus, annotations)
    question_path = ROOT / "eval" / "questions" / f"{corpus}.json"
    questions = {q["id"]: q for q in read_json(question_path)["questions"]}
    output = {"corpus": corpus, "quote_mapping": dict(mappings), "methods": {}, "per_question": {}}
    results = data["methods"]
    for method, result in results.items():
        metrics = result["metrics"]["corpus"]
        records = []
        for ranked in result["questions"]:
            question_id = ranked["id"]
            question = questions[question_id]
            item = {"legacy_rank": ranked["corpus"]["gold_rank"],
                    "question_type": question.get("question_type", "unknown"),
                    "top3": ranked["corpus"]["top10"][:3]}
            output["per_question"].setdefault(question_id, {
                "question": question["question"], "question_type": item["question_type"], "methods": {},
                "answerability": evidence.get(question_id, {}).get("answerability", "not_annotated_v2"),
            })
            if question_id in evidence:
                ids = ranked["corpus"]["ranked_ids"]
                if len(ids) < min(56, len(spans)):
                    raise ValueError(f"{corpus}/{method}/{question_id} 候选列表不足以计算 R@56")
                groups = evidence[question_id]["mapped_groups"]
                item["coverage"] = {str(k): evidence_coverage(groups, spans, ids[:k]) for k in K_VALUES}
                item["full_evidence_rank"] = next(
                    (k for k in range(1, len(ids) + 1) if evidence_coverage(groups, spans, ids[:k]) >= 1 - 1e-12), 0
                )
                item["answerability"] = evidence[question_id]["answerability"]
                records.append(item)
            output["per_question"][question_id]["methods"][method] = item
        by_type, by_answerability = defaultdict(list), defaultdict(list)
        for row in records:
            by_type[row["question_type"]].append(row)
            by_answerability[row["answerability"]].append(row)
        output["methods"][method] = {"legacy_metrics": {k: v for k, v in metrics.items() if not isinstance(v, (dict, list))},
                                     "evidence_metrics": aggregate(records),
                                     "by_question_type": {k: aggregate(v) for k, v in by_type.items()},
                                     "by_answerability": {k: aggregate(v) for k, v in by_answerability.items()},
                                     "geometry": result.get("geometry", {})}
    output["transitions"] = transitions(output["per_question"], list(results))
    return output


def transitions(per_question: dict, methods: list[str]) -> list[dict]:
    pairs = []
    if "independent_cls" in methods and "independent_mean" in methods:
        pairs.append(("independent_cls", "independent_mean"))
    if "independent_cls" in methods and "independent_cls_query_mean" in methods:
        pairs.append(("independent_cls", "independent_cls_query_mean"))
    if "independent_mean" in methods:
        pairs.extend(("independent_mean", method) for method in methods if "late" in method)
        if "independent_mean_query_cls" in methods:
            pairs.append(("independent_mean", "independent_mean_query_cls"))
    pairs.extend((method, f"{method}_query_cls") for method in methods
                 if method.startswith("late_mean_") and not method.endswith("_query_cls")
                 and f"{method}_query_cls" in methods)
    rows = []
    for before, after in pairs:
        details = []
        for question_id, question in per_question.items():
            left, right = question["methods"][before], question["methods"][after]
            old, new = left["legacy_rank"], right["legacy_rank"]
            row = {"id": question_id, "question": question["question"], "question_type": question["question_type"],
                   "legacy_before": old, "legacy_after": new, "legacy_rank_delta": new - old}
            if "full_evidence_rank" in left:
                row.update({"full_evidence_before": left["full_evidence_rank"],
                            "full_evidence_after": right["full_evidence_rank"],
                            "coverage10_before": left["coverage"]["10"], "coverage10_after": right["coverage"]["10"]})
            details.append(row)
        rows.append({"before": before, "after": after,
                     "legacy_improved": sum(row["legacy_after"] < row["legacy_before"] for row in details),
                     "legacy_worsened": sum(row["legacy_after"] > row["legacy_before"] for row in details),
                     "legacy_unchanged": sum(row["legacy_after"] == row["legacy_before"] for row in details),
                     "questions": details})
    return rows


def api_vector_alignment(summary: dict) -> dict:
    """只比较已冻结的原 API 文档向量，不复用其改写查询来冒充本地对照。"""
    import numpy as np

    names = {"哈利波特": "snapshot_ef3de5d0f05160b3", "美国众神": "snapshot_b09c208700d90beb",
             "魔戒": "snapshot_f6971dcadff13154"}
    positions = {cid: i for i, cid in enumerate(summary["candidate_ids"])}
    output = {}
    with np.load(summary["embedding_caches"]["independent"], allow_pickle=False) as baseline:
        for corpus in summary["corpora"]:
            if corpus not in names:
                continue
            path = ROOT / "cache" / "retrieval_optimization" / names[corpus]
            source = read_json(path.with_suffix(".json"))
            current = {row["chunk_id"]: row["text"] for row in (
                json.loads(line) for line in (ROOT / "processed" / "corpora" / corpus / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if line
            )}
            selected = [(i, positions[cid]) for i, cid in enumerate(source["ids"]) if cid in positions]
            if any(source["documents"][i] != current[source["ids"][i]] for i, _ in selected):
                raise ValueError(f"{corpus} 的原 API 缓存正文发生漂移，不能比较向量")
            with np.load(path.with_suffix(".npz"), allow_pickle=False) as cached:
                api = cached["vectors"][[i for i, _ in selected]].astype(np.float64)
            api /= np.linalg.norm(api, axis=1, keepdims=True)
            output[corpus] = {"n": len(selected), "source": str(path), "pooling": {}}
            for pooling in ("cls", "mean"):
                local = baseline[pooling][[i for _, i in selected]].astype(np.float64)
                local /= np.linalg.norm(local, axis=1, keepdims=True)
                cosine = (api * local).sum(axis=1)
                output[corpus]["pooling"][pooling] = {
                    "mean": float(cosine.mean()), "min": float(cosine.min()), "max": float(cosine.max()),
                    "p10": float(np.quantile(cosine, 0.1)), "median": float(np.median(cosine)),
                }
    return output


def markdown(report: dict) -> str:
    lines = ["# BGE late chunking 扩大测试的证据诊断", "",
             "保持各书全部正文候选和原分块。原题的单个 gold ID 与完整逐字证据覆盖分别计分。",
             "证据组内引用需全部覆盖；组间任一完整替代组覆盖即可。HP/AG 使用既有 v2 标注，其他书仅报告 legacy。",
             "这是纯 dense 检索开发诊断，无重排或 LLM，不代表最终回答准确率或留出集泛化。", ""]
    for title, metrics in (("45 个可回答题：主指标", report["by_answerability"]["answerable"]),
                           ("49 个全部标注题：补充指标", report["all_v2_questions"])):
        lines.extend([f"## {title}", "",
                      "45 题按既有 v2 的 answerable 标签选取，不以本次检索性能筛题；其余 3 个 ambiguous、1 个 partial 分组保存在 JSON。"
                      if title.startswith("45") else "全部 49 题包含可回答、歧义及部分可回答题，各方法使用相同题集。", "",
                      "| 方法 | 题数 | 完整证据 R@1 | R@3 | R@10 | R@56 | MRR@10 |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for method, metric in metrics.items():
            values = [metric[key] for key in ("full_evidence_r1", "full_evidence_r3", "full_evidence_r10", "full_evidence_r56")]
            lines.append(f"| {method} | {metric['n']} | " + " | ".join(f"{value:.1f}%" for value in values)
                         + f" | {metric['full_evidence_mrr10']:.4f} |")
        lines.append("")
    lines.extend(["## 分书完整标注题", "",
             "| 语料 | 方法 | v2题数 | legacy R@10 | 完整证据 R@1 | R@3 | R@10 | R@56 | 完整证据 MRR@10 |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    )
    for corpus in report["corpora"]:
        for method, row in corpus["methods"].items():
            metric = row["evidence_metrics"]
            if metric["n"]:
                values = [metric[key] for key in ("legacy_r10", "full_evidence_r1", "full_evidence_r3",
                                                  "full_evidence_r10", "full_evidence_r56")]
                lines.append(f"| {corpus['corpus']} | {method} | {metric['n']} | "
                             + " | ".join(f"{value:.1f}%" for value in values)
                             + f" | {metric['full_evidence_mrr10']:.4f} |")
            else:
                lines.append(f"| {corpus['corpus']} | {method} | 0 | {100 * row['legacy_metrics'].get('H@10', 0):.1f}% | — | — | — | — | — |")
    for corpus in report["corpora"]:
        lines.extend(["", f"## {corpus['corpus']}：指标差异与排名拆解", "",
                      f"引用定位：`{json.dumps(corpus['quote_mapping'], ensure_ascii=False)}`。"])
        for method, row in corpus["methods"].items():
            metric = row["evidence_metrics"]
            if metric["n"]:
                lines.append(f"- {method}：legacy 未进前 10 但完整证据命中 {metric['legacy_miss_but_full_evidence_hit10']} 题；"
                             f"legacy 命中但证据不完整 {metric['legacy_hit_but_incomplete_evidence10']} 题。")
        for change in corpus["transitions"]:
            lines.extend(["", f"### {change['before']} → {change['after']}", "",
                          f"指定 gold 排名改善 {change['legacy_improved']} 题、退化 {change['legacy_worsened']} 题、不变 {change['legacy_unchanged']} 题。",
                          "", "| 题目 | 类型 | legacy排名 | 完整证据排名 | 前10证据覆盖 |", "|---|---|---:|---:|---:|"])
            for row in sorted(change["questions"], key=lambda row: (-abs(row["legacy_rank_delta"]), row["id"]))[:15]:
                full = f"{row['full_evidence_before']} → {row['full_evidence_after']}" if "full_evidence_before" in row else "—"
                cover = f"{row['coverage10_before']:.0%} → {row['coverage10_after']:.0%}" if "coverage10_before" in row else "—"
                lines.append(f"| {row['id']}：{row['question'].replace('|', '/')} | {row['question_type']} | "
                             f"{row['legacy_before']} → {row['legacy_after']} | {full} | {cover} |")
        lines.extend(["", "类型分组、可回答性分组、所有逐题变化及向量几何诊断见同目录 `diagnostics.json`。"])
    lines.extend(["", "## 合并候选的向量几何摘要", "", "```json",
                  json.dumps(report["geometry"], ensure_ascii=False, indent=2), "```",
                  "", "## 原 API 向量与本地独立表示的一致性", "",
                  "只比对已有缓存和本次本地向量，没有调用 API。余弦接近 1 表示文档向量接近；查询文本和完整检索流程仍可能不同。",
                  "", "```json", json.dumps(report["api_vector_alignment"], ensure_ascii=False, indent=2), "```"])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "artifacts" / "late_chunking_expanded")
    args = parser.parse_args()
    summary = read_json(args.directory / "summary.json")
    annotations = read_json(ROOT / "eval" / "experiments" / "formal_baseline" / "gold_v2.json")
    corpus_files = summary.get("corpus_files") or [f"{corpus.rstrip('!')}.json" for corpus in summary["corpora"]]
    corpus_results = [read_json(args.directory / name) for name in corpus_files]
    for corpus_result in corpus_results:
        validate_corpus_result(summary, corpus_result)
    report = {"source_summary": str(args.directory / "summary.json"), "scope": summary.get("scope"),
              "corpora": [analyze_corpus(corpus_result, annotations) for corpus_result in corpus_results],
              "geometry": summary["geometry"], "api_vector_alignment": api_vector_alignment(summary)}
    records = defaultdict(list)
    answerability_records = defaultdict(lambda: defaultdict(list))
    for corpus in report["corpora"]:
        for question in corpus["per_question"].values():
            for method, row in question["methods"].items():
                if "coverage" in row:
                    records[method].append(row)
                    answerability_records[row["answerability"]][method].append(row)
    report["all_v2_questions"] = {method: aggregate(rows) for method, rows in records.items()}
    report["by_answerability"] = {
        label: {method: aggregate(rows) for method, rows in methods.items()}
        for label, methods in answerability_records.items()
    }
    (args.directory / "diagnostics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.directory / "diagnostics.md").write_text(markdown(report), encoding="utf-8")
    print(f"证据诊断已写入 {args.directory / 'diagnostics.md'}", flush=True)


if __name__ == "__main__":
    main()
