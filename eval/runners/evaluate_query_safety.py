"""复用两部书的冻结输入与累计服务预算，验证查询和回答护栏修复。"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import asdict
from types import SimpleNamespace

import evaluate_lightweight_scheme as experiment
from evaluate_retrieval_optimization import write_json

from llm import build_answer_messages, get_validated_response
from llm.client import deepseek_model, normalize_deepseek_model

BASE = experiment.OUT
OUT = BASE.parent / "query_safety"
QUOTE_INSTRUCTION = (
    "Copy each evidence quote as a continuous literal excerpt. Do not delete words or join separate passages; "
    "return separate quotes instead. Escape all ASCII double quotes inside JSON strings.\n"
)


def read(directory, name):
    return json.loads((directory / name).read_text(encoding="utf-8"))


def questions():
    return {q["id"]: q for b in read(BASE, "prepared.json")["books"] for q in b["questions"]}


def messages(record, question):
    plan = record["plan"]
    multi = bool(record.get("decomposition_routes"))
    return build_answer_messages(context_text=record["context_text"],
        question=record.get("answer_question", question), core_question=question if multi else plan["core_question"],
        retrieval_focus="Multi-query RAG verification: answer each sub-question, then synthesize." if multi else plan["retrieval_focus"],
        premise_claims=[question] if multi else plan["premise_claims"])


def cached_response(record, question, *, directory=BASE, phase="answer"):
    # 原始记录固定旧提示，回放只比较校验行为，不声称生成质量提高。
    api_messages = messages(record, question)
    if directory == BASE:
        api_messages[0]["content"] = api_messages[0]["content"].replace(QUOTE_INSTRUCTION, "")
        api_messages[0]["content"] = api_messages[0]["content"].split("\n20. Read all retrieved passages", 1)[0]
    model = deepseek_model()
    kwargs = dict(model=normalize_deepseek_model(model), messages=api_messages, temperature=.1,
                  response_format={"type": "json_object"}, max_tokens=2048, reasoning_effort="none")
    key = experiment.digest(["https://api.deepseek.com", model, kwargs])
    path = directory / "llm_cache" / f"{phase}-{key}.json"
    return read(path.parent, path.name), api_messages


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ("prepared.json", "chunk_decision.json", "embedding_attempts.json", "rerank_attempts.json"):
        if not (OUT / name).exists():
            shutil.copy2(BASE / name, OUT / name)
    shutil.copytree(BASE / "vectors", OUT / "vectors", dirs_exist_ok=True)
    write_json(OUT / "baseline.json", {"source": str(BASE), "baseline_calls": {
        phase: len(read(BASE, f"{phase}_attempts.json")) for phase in ("embedding", "rerank")}})
    replay()


def replay():
    qs, records = questions(), {}
    old_answers = read(BASE, "answers.json")
    rows = [r for r in read(BASE, "retrieval.json") if r["size"] == 500 and r["expand"]] + read(BASE, "query_results.json")
    for row in rows:
        for qid, record in row["records"].items():
            response, api_messages = cached_response(record, qs[qid]["question"])
            raw = response["choices"][0]["message"]["content"]
            client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=raw))]))))
            result = get_validated_response(client, api_messages, retries=0,
                allow_open_ended="open_ended" in record["plan"]["query_modes"])
            key = f"{'on' if row['query_on'] else 'off'}:{qid}"
            records[key] = {"previous_blocked": old_answers[key]["response"]["is_blocked"],
                            "response": result.model_dump(), "raw_response_sha256": experiment.digest(raw)}
    if len(records) != 98:
        raise ValueError("缓存回放不完整")
    write_json(OUT / "validation_replay.json", records)
    print({mode: sum(r["response"]["is_blocked"] for k,r in records.items() if k.startswith(mode+":"))
           for mode in ("off", "on")}, flush=True)


def answers(*, refined=False):
    rows = read(OUT, "query_results.json")
    if len(rows) != 2 or not all(r["valid"] for r in rows):
        raise ValueError("必须先完成有效检索")
    client, qs = experiment.RecordedClient("answer_refined" if refined else "answer", 49), questions()
    path = OUT / ("answers_refined.json" if refined else "answers.json")
    records = read(OUT, path.name) if path.exists() else {}
    try:
        for row in rows:
            entries = sorted(row["records"].items(), key=lambda item: item[0] not in {"hp-15", "ag-07", "ag-19"})
            for qid, record in entries:
                if qid in records:
                    continue
                result = get_validated_response(client, messages(record, qs[qid]["question"]), retries=0,
                    model=client.model, allow_open_ended=not record.get("decomposition_routes") and
                    "open_ended" in record["plan"]["query_modes"])
                if any(a["status"] != "complete" for a in client.records):
                    raise RuntimeError("官方请求失败，停止且不把失败计作质量退步")
                records[qid] = {"response": result.model_dump(), "context_sha256": experiment.digest(record["context_text"])}
                write_json(path, records)
                print(f"回答 {qid}，blocked={result.is_blocked}", flush=True)
    finally:
        client.client.close()


def recheck_plans():
    from retrieval.query import _safe_sub_questions

    records = {}
    existing = read(OUT, "query_plans.json")
    if not (OUT / "query_plans_initial.json").exists():
        write_json(OUT / "query_plans_initial.json", existing)
        write_json(OUT / "query_results_initial.json", read(OUT, "query_results.json"))
    # 复用同一批模型计划，其余字段不变，单独验证最终拆分护栏。
    for qid, record in read(OUT, "query_plans_initial.json").items():
        plan = dict(record["plan"])
        parts = _safe_sub_questions(plan["original_query"], plan["sub_questions"])
        plan.update(should_decompose=bool(parts), sub_questions=[asdict(part) for part in parts])
        records[qid] = record | {"plan": plan}
    write_json(OUT / "query_plans.json", records)
    print({"decomposed": sum(r["plan"]["should_decompose"] for r in records.values())}, flush=True)


def retry_original_json():
    record = next(r["records"]["hp-19"] for r in read(BASE, "query_results.json") if "hp-19" in r["records"])
    raw_response, api_messages = cached_response(record, questions()["hp-19"]["question"])
    retry_response(record, raw_response, api_messages, "format_retry")


def retry_quote():
    record = next(r["records"]["ag-07"] for r in read(OUT, "query_results.json") if "ag-07" in r["records"])
    raw_response, api_messages = cached_response(record, questions()["ag-07"]["question"],
                                                directory=OUT, phase="answer_refined")
    retry_response(record, raw_response, api_messages, "quote_retry")


def retry_response(record, raw_response, api_messages, phase):
    client = experiment.RecordedClient(phase, 1)
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                content=raw_response["choices"][0]["message"]["content"]))])
        return client.create(**kwargs)

    replay_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    try:
        result = get_validated_response(replay_client, api_messages, retries=1, model=client.model)
        if any(r["status"] != "complete" for r in client.records):
            raise RuntimeError("纠错请求失败")
        write_json(OUT / f"{phase}.json", {"response": result.model_dump(), "new_requests": len(client.records),
                   "original_response_sha256": experiment.digest(raw_response), "context_sha256": experiment.digest(record["context_text"])})
        print({f"{phase}_blocked": result.is_blocked}, flush=True)
    finally:
        client.client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True,
                        choices=("prepare", "replay", "query", "recheck-plans", "evaluate", "fill-rerank", "answers", "refine-answers", "retry-json", "retry-quote"))
    phase = parser.parse_args().phase
    experiment.OUT = OUT
    actions = {"prepare": prepare, "replay": replay, "query": experiment.query_plans,
               "evaluate": lambda: experiment.evaluate(query_on=True), "fill-rerank": experiment.fill_rerank,
               "answers": answers, "refine-answers": lambda: answers(refined=True),
               "retry-json": retry_original_json, "retry-quote": retry_quote, "recheck-plans": recheck_plans}
    actions[phase]()


if __name__ == "__main__":
    main()
