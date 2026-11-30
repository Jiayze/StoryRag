"""只恢复用户明确批准的一个重排超时批；保留两次尝试，仍受原预算限制。"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_public_story_models import ModelRun, digest, ledger_attempts, rerank_key, write_json


def find_failed_batch(run, cache_key):
    dense = json.loads((run.out / "dense.json").read_text(encoding="utf-8"))
    if dense["manifest_sha256"] != run.manifest_sha256:
        raise ValueError("召回候选不属于本轮冻结输入")
    chunks = run.validate_rows(dense["rows"])
    queries = {row["id"]: row["question"] for row in run.inputs["queries"]}
    endpoint, model = run.manifest["endpoints"]["rerank"], run.manifest["models"]["rerank"]
    cached = {path.stem for path in (run.cache / "pairs").glob("*.json")}
    for row in dense["rows"]:
        query = queries[row["id"]]
        missing, seen = [], set()
        for chunk_id in row["candidate_ids"]:
            chunk = chunks[chunk_id]
            key = rerank_key(endpoint, model, query, chunk["text"])
            if key not in cached and key not in seen:
                missing.append((key, chunk))
                seen.add(key)
        for start in range(0, len(missing), run.manifest["rerank_batch"]):
            batch = missing[start:start + run.manifest["rerank_batch"]]
            if digest([endpoint, model, query, [key for key, _ in batch]]) == cache_key:
                return query, batch
    raise ValueError("不能从冻结原文与当前成功缓存重建原超时批，不发送请求")


def call_rerank(endpoint, model, query, batch):
    import httpx

    from retrieval.config import rerank_api_key

    with httpx.Client(timeout=180, follow_redirects=False) as client:
        response = client.post(endpoint, headers={"Authorization": "Bearer " + rerank_api_key()},
                               json={"model": model, "query": query,
                                     "documents": [chunk["text"] for _, chunk in batch],
                                     "top_n": len(batch), "return_documents": False})
        response.raise_for_status()
        data = response.json()
    values = data["results"]
    scores = {value["index"]: float(value["relevance_score"]) for value in values}
    if (len(values) != len(batch) or set(scores) != set(range(len(batch)))
            or any(not math.isfinite(score) for score in scores.values())):
        raise ValueError("恢复响应索引、数量或分数无效")
    return [{"cache_key": key, "score": scores[index]} for index, (key, _) in enumerate(batch)], data.get("usage")


def recover(run, cache_key, *, authorize=False, call=call_rerank):
    if not authorize or not run.approved:
        raise ValueError("必须显式批准本清单的一次超时恢复")
    matches = [row for row in run.ledger.record["attempts"]
               if row["kind"] == "rerank" and row["cache_key"] == cache_key]
    if len(matches) != 1 or matches[0].get("error_type") != "ReadTimeout":
        raise ValueError("只接受唯一的已记录重排超时批")
    original = matches[0]
    expected_path = run.cache / "rerank" / (cache_key + ".json")
    if Path(original["cache_path"]).resolve() != expected_path.resolve():
        raise ValueError("恢复缓存路径必须属于本实验原重排批")
    if run.validate_attempt_cache(original):
        run.ledger.reconcile(run.validate_attempt_cache)
        return {"new_requests": 0, "cached": True}
    if original.get("recovery_attempts"):
        raise RuntimeError("该超时批已使用一次恢复机会，不再次外发")
    unresolved = [row for row in ledger_attempts(run.ledger.record) if row["status"] in {"pending", "failed"}]
    if unresolved != [original] or original["status"] != "failed":
        raise RuntimeError("还有其他未完成请求，不能恢复此批")
    query, batch = find_failed_batch(run, cache_key)
    chars = sum(len(query) + len(chunk["text"]) for _, chunk in batch)
    if chars != original["input_chars"] or len(batch) != original["units"]:
        raise ValueError("恢复批与原记录的文本数量或字符数不同")
    additions = {"rerank_requests": 1, "rerank_pairs": len(batch), "rerank_chars": chars}
    totals = run.ledger.totals()
    if any(totals.get(key, 0) + value > run.ledger.budget[key] for key, value in additions.items()):
        raise RuntimeError("显式恢复将超过原批准预算")
    retry = {key: original[key] for key in ("kind", "cache_key", "cache_path", "units", "input_chars")}
    retry.update(status="pending", attempt_id=digest([run.manifest_sha256, cache_key, "explicit-recovery"]),
                 authorization="用户于2026-10-04接受并要求执行包含一次超时恢复的计划")
    original["recovery_attempts"] = [retry]
    write_json(run.ledger.path, run.ledger.record)
    started = time.perf_counter()
    try:
        pairs, usage = call(run.manifest["endpoints"]["rerank"], run.manifest["models"]["rerank"], query, batch)
        write_json(Path(original["cache_path"]), {"cache_key": cache_key, "pairs": pairs})
        for pair in pairs:
            write_json(run.cache / "pairs" / (pair["cache_key"] + ".json"), pair)
        retry.update(seconds=time.perf_counter() - started, usage=usage, usage_available=usage is not None,
                     status="complete")
        original["status"] = "recovered"
        write_json(run.ledger.path, run.ledger.record)
    except Exception as error:
        retry.update(seconds=time.perf_counter() - started, status="failed", error_type=type(error).__name__,
                     http_status=getattr(getattr(error, "response", None), "status_code", None))
        write_json(run.ledger.path, run.ledger.record)
        raise RuntimeError("显式恢复失败，已停止，不再重试") from None
    return {"new_requests": 1, "rerank_pairs": len(batch), "rerank_chars": chars, "cached": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cache-key", required=True)
    parser.add_argument("--approved-manifest-sha256", required=True)
    parser.add_argument("--authorize-single-retry", action="store_true")
    args = parser.parse_args()
    run = ModelRun(**({"out": args.out} if args.out else {}),
                   approved_manifest_sha256=args.approved_manifest_sha256, scope="raw-light")
    print(json.dumps(recover(run, args.cache_key, authorize=args.authorize_single_retry), ensure_ascii=False))


if __name__ == "__main__":
    main()
