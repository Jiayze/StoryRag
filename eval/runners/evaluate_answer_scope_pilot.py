"""冻结原文条件与一个回答候选；新题只作预实验，服务调用按整轮上限记账。"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval" / "runners"))

import evaluate_lightweight_scheme as experiment
import evaluate_query_safety as safety
from evaluate_retrieval_optimization import corpus_artifacts, write_json

from llm import build_answer_messages, get_validated_response
from llm.client import deepseek_model
from llm.prompts import render_constrained_answer_prompt

OUT = ROOT / "eval/experiments/answer_scope_pilot"
MAX_CALLS = 100
DEV_IDS = ("hp-14", "hp-15", "hp-19", "hp-23", "hp-01", "hp-22",
           "ag-05", "ag-07", "ag-17", "ag-19", "ag-12", "ag-21")
SCOPE_INSTRUCTION = (
    "\n[Answer Scope Policy]\n"
    "Answer each detail asked in the original question explicitly, using the minimum sufficient explanation. "
    "Do not add unrelated plot events or background facts. Every factual assertion in answer, reason and "
    "premise_correction must be supported by the supplied references. If a requested detail is unsupported, "
    "state that limitation without inventing it. Source descriptions may use only the supplied chapter, "
    "chunk identifiers or character offsets; a chunk identifier is not an original paragraph number."
)


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def sha(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def locate_evidence(item, chapters):
    """标注必须唯一定位到连续原文；坐标独立于分块大小。"""
    found = []
    for evidence in item["evidence"]:
        chapter = chapters[evidence["chapter_id"]]
        quote = evidence["quote"]
        if not quote.strip() or chapter["text"].count(quote) != 1:
            raise ValueError(f"{item['id']}证据缺失或不能唯一定位")
        start = chapter["text"].index(quote)
        found.append({"chapter_id": chapter["chapter_id"], "doc_id": chapter["doc_id"],
                      "start": start, "end": start + len(quote), "quote": quote})
    if not found or not item["required_facts"]:
        raise ValueError("题目必须先标必要事实与证据")
    return found


def render_context(blocks):
    return "\n\n".join(
        f"[Source] {block['corpus']} / {block['chapter']} / {block['id']}\n"
        f"[Original Character Range] {block['char_start']}:{block['char_end']}\n"
        f"[Context Role] Primary Evidence\n[Text]\n{block['text']}"
        for block in blocks)


def context_for(item, chapters, payload):
    spans = locate_evidence(item, chapters)
    windows = {}
    for span in spans:
        chapter = chapters[span["chapter_id"]]
        lo, hi = max(0, span["start"] - 220), min(len(chapter["text"]), span["end"] + 220)
        windows.setdefault(chapter["chapter_id"], []).append((lo, hi))
    blocks = []
    for chapter_id, intervals in windows.items():
        chapter, merged = chapters[chapter_id], []
        for lo, hi in sorted(intervals):
            if merged and lo <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
            else:
                merged.append((lo, hi))
        for lo, hi in merged:
            blocks.append({"id": f"source_{chapter_id}_{lo}_{hi}", "corpus": item["corpus"],
                "chapter": chapter["title"], "chapter_id": chapter_id,
                "char_start": chapter["char_start"] + lo, "char_end": chapter["char_start"] + hi,
                "text": chapter["text"][lo:hi], "annotated_evidence": True})
    question_terms = {item["question"][i:i + 2] for i in range(len(item["question"]) - 1)}
    candidates = []
    for chunk_id, text, meta in zip(payload["ids"], payload["documents"], payload["metadatas"], strict=False):
        if meta["chapter_id"] in windows:
            continue
        score = sum(term in text for term in question_terms)
        candidates.append((score, sha([item["id"], chunk_id]), {
            "id": chunk_id, "corpus": item["corpus"], "chapter": meta["chapter"],
            "chapter_id": meta["chapter_id"], "char_start": meta["char_start"],
            "char_end": meta["char_end"], "text": text, "annotated_evidence": False}))
    distractors = [r[2] for r in sorted(candidates, key=lambda r: (-r[0], r[1]))[:2]]
    # 位置由题号哈希预先确定，避免把gold永远放首位；不是实际召回评测。
    position = int(sha(item["id"])[:8], 16) % (len(distractors) + 1)
    blocks = distractors[:position] + blocks + distractors[position:]
    context = render_context(blocks)
    if any(span["quote"] not in context for span in spans) or sum(len(b["text"]) for b in blocks) > 6000:
        raise ValueError("提供证据不完整或超出正文预算")
    return {"spans": spans, "blocks": blocks, "context_text": context, "context_sha256": sha(context)}


def make_messages(record, variant, prompts):
    messages = build_answer_messages(context_text=record["context_text"], question=record["question"])
    messages[0]["content"] = prompts[variant]
    return messages


def freeze():
    candidates = read("candidates_hp.json") + read("candidates_ag.json")
    if len(candidates) != 40 or len({q["id"] for q in candidates}) != 40 or len({(q["corpus"], q["event_id"]) for q in candidates}) != 40:
        raise ValueError("预实验须40题，题号与事件不重复")
    previous = safety.read(safety.BASE, "prepared.json")
    books = {b["payload"]["corpus"]: b for b in previous["books"] if b["size"] == 500}
    if Counter(q["corpus"] for q in candidates) != Counter({"哈利波特": 20, "美国众神": 20}):
        raise ValueError("两部书各20题")
    source = {corpus: {c["chapter_id"]: c for c in corpus_artifacts(corpus)[0]} for corpus in books}
    records = []
    for item in sorted(candidates, key=lambda q: q["id"]):
        context = context_for(item, source[item["corpus"]], books[item["corpus"]]["payload"])
        chapter_group = item["corpus"] + ":" + ",".join(sorted({e["chapter_id"] for e in item["evidence"]}))
        overlaps = []
        for legacy_id, legacy_spans in books[item["corpus"]]["spans"].items():
            for span in context["spans"]:
                origin = source[item["corpus"]][span["chapter_id"]]["char_start"]
                if any(doc == span["doc_id"] and lo < origin + span["end"] and hi > origin + span["start"]
                       for doc, lo, hi in legacy_spans):
                    overlaps.append(legacy_id)
                    break
        records.append(item | context | {"case_type": "evidence_provided", "new_question": True,
                                        "resampling_group": chapter_group,
                                        "legacy_gold_region_overlap": sorted(set(overlaps))})
    # 同题移除证据只检查证据不足行为，不扩大独立事件数。
    for corpus in books:
        for original in [r for r in records if r["corpus"] == corpus][:2]:
            blocks = [b for b in original["blocks"] if not b["annotated_evidence"]]
            masked = original | {"id": original["id"] + "-masked", "parent_id": original["id"],
                                "case_type": "evidence_removed", "new_question": False,
                                "blocks": blocks, "context_text": render_context(blocks)}
            masked["context_sha256"] = sha(masked["context_text"])
            if any(span["quote"] in masked["context_text"] for span in original["spans"]):
                raise ValueError("缺证据对照仍含标注证据")
            records.append(masked)
    baseline = render_constrained_answer_prompt()
    prompts = {"baseline": baseline, "candidate": baseline + SCOPE_INSTRUCTION}
    development = []
    rows = safety.read(safety.OUT, "query_results.json")
    questions = safety.questions()
    for qid in DEV_IDS:
        old = next(row["records"][qid] for row in rows if qid in row["records"])
        messages = safety.messages(old, questions[qid]["question"])
        development.append({"id": qid, "question": questions[qid]["question"],
                            "context_text": old["context_text"], "context_sha256": sha(old["context_text"]),
                            "allow_open_ended": not old.get("decomposition_routes") and
                            "open_ended" in old["plan"]["query_modes"],
                            "baseline_messages": messages})
    frozen = {"purpose": "回答层原文充分条件预实验，不是端到端召回或正式泛化验证",
              "questions": records, "development": development, "prompts": prompts,
              "formal_db_hash": previous["formal_db_hash"], "new_questions": 40,
              "distinct_annotated_events": 40,
              "chapter_groups": len({r["resampling_group"] for r in records}),
              "independence_limitations": "两部书部分新题与旧题共享章节或大场景，40题不视为40个已证明独立的统计样本；同题干预共用事件与章节分组。",
              "input_sha256": sha([records, development, prompts]),
              "source_sha256": {corpus: sha(list(chapters.values())) for corpus,chapters in source.items()}}
    if (OUT / "prepared.json").exists() and read("prepared.json")["input_sha256"] != frozen["input_sha256"]:
        raise ValueError("冻结后输入变化，须另建版本，不能覆盖原实验")
    write_json(OUT / "prepared.json", frozen)
    requests = [make_messages(r, v, prompts) for r in records for v in prompts]
    requests += [copy.deepcopy(r["baseline_messages"]) for r in development]
    for messages in requests[-len(development):]:
        messages[0]["content"] += SCOPE_INSTRUCTION
    plan = {"endpoint": "https://api.deepseek.com", "max_answer_calls": MAX_CALLS,
            "model": deepseek_model(),
            "pilot_calls": 88, "development_calls": 12, "new_questions": 40,
            "masked_controls": 4, "max_output_tokens_per_call": 2048,
            "total_input_characters": sum(len(m["content"]) for request in requests for m in request),
            "new_document_embedding_calls": 0, "rerank_calls": 0,
            "input_sha256": frozen["input_sha256"], "authorization": "pending_new_question_scope"}
    write_json(OUT / "service_plan.json", plan)
    (OUT / "baseline_prompt.txt").write_text(baseline, encoding="utf-8")
    (OUT / "candidate_prompt.txt").write_text(prompts["candidate"], encoding="utf-8")
    print(json.dumps(plan, ensure_ascii=False, indent=2))


def verify_frozen():
    data = read("prepared.json")
    if sha([data["questions"], data["development"], data["prompts"]]) != data["input_sha256"]:
        raise ValueError("冻结输入被修改")
    if experiment.formal_hash() != data["formal_db_hash"]:
        raise ValueError("正式库变化，须重新审计")
    return data


def answers(development=False):
    data = verify_frozen()
    approval = read("service_authorization.json")
    if approval.get("approved") is not True or approval.get("input_sha256") != data["input_sha256"] or approval.get("max_answer_calls") != MAX_CALLS:
        raise ValueError("调用范围尚未获得匹配授权")
    if deepseek_model() != read("service_plan.json")["model"]:
        raise ValueError("模型与冻结调用范围不一致")
    phase = "development" if development else "pilot"
    ledgers = [read(path.name) for path in OUT.glob("*_attempts.json")]
    if any(r["status"] != "complete" for ledger in ledgers for r in ledger):
        raise ValueError("已有未完成服务调用，停止且不自动重发")
    if sum(len(ledger) for ledger in ledgers) > MAX_CALLS:
        raise ValueError("整轮调用账本已超过上限")
    current = read(f"{phase}_attempts.json") if (OUT / f"{phase}_attempts.json").exists() else []
    maximum = len(current) + MAX_CALLS - sum(len(ledger) for ledger in ledgers)
    experiment.OUT = OUT
    client = experiment.RecordedClient(phase, maximum)
    output = read(f"{phase}_answers.json") if (OUT / f"{phase}_answers.json").exists() else {}
    try:
        for record in data["development"] if development else data["questions"]:
            for variant in ("candidate",) if development else ("baseline", "candidate"):
                key = f"{variant}:{record['id']}"
                if key in output:
                    continue
                if development:
                    messages = copy.deepcopy(record["baseline_messages"])
                    messages[0]["content"] += SCOPE_INSTRUCTION
                else:
                    messages = make_messages(record, variant, data["prompts"])
                result = get_validated_response(client, messages, retries=0, model=client.model,
                                                allow_open_ended=record.get("allow_open_ended", False))
                if any(r["status"] != "complete" for r in client.records):
                    raise RuntimeError("服务失败，停止，不计为质量失败")
                output[key] = {"response": result.model_dump(), "context_sha256": record["context_sha256"],
                               "input_sha256": sha(messages)}
                write_json(OUT / f"{phase}_answers.json", output)
                print(f"完成{phase} {key}", flush=True)
    finally:
        client.client.close()


def export_blind():
    data, answers_data = verify_frozen(), read("pilot_answers.json")
    expected = {f"{variant}:{r['id']}" for r in data["questions"] for variant in data["prompts"]}
    if set(answers_data) != expected:
        raise ValueError("预实验两组回答未完整返回")
    exports, mapping = [], {}
    for record in data["questions"]:
        order = ("baseline", "candidate") if int(sha(record["id"])[0], 16) % 2 else ("candidate", "baseline")
        for index, variant in enumerate(order):
            key, blind_id = f"{variant}:{record['id']}", f"{record['id']}:{index}"
            if answers_data[key]["context_sha256"] != record["context_sha256"]:
                raise ValueError("回答与冻结上下文不一致")
            mapping[blind_id] = key
            exports.append({"blind_id": blind_id, "question": record["question"],
                "required_facts": record["required_facts"], "case_type": record["case_type"],
                "context_text": record["context_text"], "response": answers_data[key]["response"]})
    write_json(OUT / "blind_review.json", sorted(exports, key=lambda r: sha(r["blind_id"])))
    write_json(OUT / "blind_key.json", mapping)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("freeze", "verify", "development", "answers", "blind"), required=True)
    phase = parser.parse_args().phase
    {"freeze": freeze, "verify": verify_frozen, "development": lambda: answers(True),
     "answers": answers, "blind": export_blind}[phase]()
