"""冻结公开小说题的向量、辅助索引和重排对照；默认只读缓存。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval" / "runners"))
OUT = ROOT / "eval/experiments/public_story_models"
ALLOWED_ENDPOINTS = {
    "embedding": {"https://api.siliconflow.cn/v1"},
    "rerank": {"https://api.siliconflow.cn/v1/rerank"},
    "generation": {"https://api.deepseek.com", "https://api.deepseek.com/v1"},
}


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    for attempt in range(60):
        try:
            temporary.replace(path)
            return
        except PermissionError as error:
            # Windows 读者短暂占用目标文件时，仅重试本地原子替换，不重试模型请求。
            if getattr(error, "winerror", None) not in {5, 32, 33} or attempt == 59:
                raise
            time.sleep(0.25)


def embedding_key(endpoint, model, texts):
    return digest([endpoint, model, texts])


def rerank_key(endpoint, model, query, text):
    return digest([endpoint, model, query, text])


def generation_key(endpoint, model, prompt, max_output_tokens, item):
    return digest([endpoint, model, prompt, max_output_tokens, "none", item])


def validate_vectors(vectors, count):
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.shape != (count, 1024) or not np.isfinite(vectors).all():
        raise ValueError("向量数量、1024 维度或有限数检查失败")
    if (np.linalg.norm(vectors, axis=1) == 0).any():
        raise ValueError("不能接受零向量")
    return vectors


def ledger_attempts(record):
    """显式超时恢复保留原记录，并将唯一一次新增尝试计入相同预算。"""
    for row in record["attempts"]:
        yield row
        recoveries = row.get("recovery_attempts", [])
        if len(recoveries) > 1:
            raise ValueError("每个超时请求只允许一次显式恢复")
        for recovery in recoveries:
            if (row["kind"] != "rerank" or row.get("error_type") != "ReadTimeout"
                    or any(recovery[field] != row[field] for field in
                           ("kind", "cache_key", "cache_path", "units", "input_chars"))
                    or not recovery.get("attempt_id")):
                raise ValueError("恢复尝试必须属于同一原始重排超时请求")
            yield recovery


class Ledger:
    """先落盘再外发；未完成请求和失败请求同样占用额度。"""

    def __init__(self, path, manifest_sha256, budget):
        self.path, self.budget = Path(path), budget
        self.record = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {
            "manifest_sha256": manifest_sha256, "attempts": [],
        }
        if self.record["manifest_sha256"] != manifest_sha256:
            raise ValueError("请求账本不属于当前冻结清单")

    def totals(self):
        result = defaultdict(int)
        for row in ledger_attempts(self.record):
            kind = row["kind"]
            result[kind + "_requests"] += 1
            result[kind + "_chars"] += row["input_chars"]
            if kind != "generation":
                result[kind + ("_inputs" if kind == "embedding" else "_pairs")] += row["units"]
        return dict(result)

    def reconcile(self, validate_cache):
        changed = False
        for row in ledger_attempts(self.record):
            if row["status"] in {"pending", "failed"}:
                if not validate_cache(row):
                    raise RuntimeError("存在未恢复的失败或中断请求，停止且不自动重试")
                row["status"], changed = "recovered", True
        if changed:
            write_json(self.path, self.record)

    def begin(self, kind, key, input_chars, units, cache_path):
        if any(r["status"] in {"pending", "failed"} for r in ledger_attempts(self.record)):
            raise RuntimeError("存在未完成请求，不能继续外发")
        if any(r["kind"] == kind and r["cache_key"] == key for r in self.record["attempts"]):
            raise RuntimeError("已尝试的缓存键缺少有效缓存，不能再次外发")
        totals = self.totals()
        additions = {kind + "_requests": 1, kind + "_chars": input_chars}
        if kind != "generation":
            additions[kind + ("_inputs" if kind == "embedding" else "_pairs")] = units
        if any(totals.get(k, 0) + n > self.budget[k] for k, n in additions.items()):
            raise RuntimeError("下一次请求将超过已冻结的授权预算")
        row = {"kind": kind, "cache_key": key, "input_chars": input_chars, "units": units,
               "cache_path": str(cache_path), "status": "pending"}
        self.record["attempts"].append(row)
        write_json(self.path, self.record)
        return row

    def finish(self, row, error=None):
        row["status"] = "failed" if error else "complete"
        if error:
            row["error_type"] = type(error).__name__
            row["http_status"] = getattr(error, "status_code", getattr(getattr(error, "response", None), "status_code", None))
        write_json(self.path, self.record)


def ranked_ids(items, vectors, query_vector):
    if not items:
        return []
    vectors = np.asarray(vectors, dtype=np.float32)
    query_vector = np.asarray(query_vector, dtype=np.float32)
    scores = vectors @ query_vector / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(query_vector))
    return sorted(zip(items, scores.tolist(), strict=False), key=lambda pair: (-pair[1], pair[0]["id"]))


def dense_candidates(raw_ranked, secondary_ranked=(), *, fetch_k=56, raw_reserved=40, secondary_budget=16):
    """保留原文候选，再按等权倒数排名融合辅助路线的父块。"""
    if not secondary_ranked:
        return [item["id"] for item, _ in raw_ranked[:fetch_k]]
    chosen = [item["id"] for item, _ in raw_ranked[:raw_reserved]]
    scores = defaultdict(float)
    for route in secondary_ranked:
        seen = set()
        for rank, (item, _) in enumerate(route, 1):
            parent = item.get("source_chunk_id", item["id"])
            if parent not in seen:
                scores[parent] += 1 / (60 + rank)
                seen.add(parent)
    for parent in sorted(scores, key=lambda key: (-scores[key], key)):
        if parent not in chosen:
            chosen.append(parent)
            if len(chosen) >= min(fetch_k, raw_reserved + secondary_budget):
                break
    for item, _ in raw_ranked:
        if len(chosen) >= fetch_k:
            break
        if item["id"] not in chosen:
            chosen.append(item["id"])
    return chosen[:fetch_k]


class ModelRun:
    def __init__(self, out=OUT, approved_manifest_sha256=None, limit=None, scope="raw-light"):
        self.out = Path(out).resolve()
        if not self.out.is_relative_to(ROOT.resolve()):
            raise ValueError("实验目录必须位于项目内")
        self.manifest_sha256 = file_sha256(self.out / "manifest.json")
        self.manifest = json.loads((self.out / "manifest.json").read_text(encoding="utf-8"))
        for name in ("inputs", "gold"):
            if file_sha256(self.out / (name + ".json")) != self.manifest[name + "_sha256"]:
                raise ValueError("冻结输入或 gold 的文件摘要不符")
        for kind, allowed in ALLOWED_ENDPOINTS.items():
            if self.manifest["endpoints"][kind].rstrip("/") not in allowed:
                raise ValueError("只允许冻结清单中的官方服务目的地")
        self.inputs = json.loads((self.out / "inputs.json").read_text(encoding="utf-8"))
        self.gold = json.loads((self.out / "gold.json").read_text(encoding="utf-8"))["questions"]
        query_ids, gold_ids = [q["id"] for q in self.inputs["queries"]], [q["id"] for q in self.gold]
        if len(set(query_ids)) != len(query_ids) or len(set(gold_ids)) != len(gold_ids) or set(query_ids) != set(gold_ids):
            raise ValueError("冻结查询和 gold 必须包含同一批唯一题目 ID")
        if "questions" in self.manifest and self.manifest["questions"] != len(query_ids):
            raise ValueError("冻结题量与清单不符")
        self.approved = approved_manifest_sha256 == self.manifest_sha256
        if approved_manifest_sha256 and not self.approved:
            raise ValueError("授权清单摘要不符")
        self.limit, self.new_requests, self.missing = limit, 0, defaultdict(int)
        if scope not in {"raw-light", "full"}:
            raise ValueError("未知模型对照范围")
        self.scope = scope
        self.cache = self.out / "cache"
        budget = self.manifest.get("scope_budgets", {}).get(scope, self.manifest["max_budget"])
        self.ledger = Ledger(self.out / "attempts.json", self.manifest_sha256, budget)

    def validate_attempt_cache(self, row):
        path = Path(row["cache_path"]).resolve()
        if not path.is_relative_to(self.cache.resolve()) or not path.exists():
            return False
        try:
            if row["kind"] == "embedding":
                with np.load(path, allow_pickle=False) as data:
                    if str(data["cache_key"].item()) != row["cache_key"]:
                        return False
                    validate_vectors(data["vectors"], row["units"])
            else:
                data = json.loads(path.read_text(encoding="utf-8"))
                if data["cache_key"] != row["cache_key"]:
                    return False
                if row["kind"] == "rerank" and (
                    len(data["pairs"]) != row["units"] or
                    any(not math.isfinite(pair["score"]) for pair in data["pairs"])
                ):
                    return False
                if row["kind"] == "rerank":
                    for pair in data["pairs"]:
                        write_json(self.cache / "pairs" / (pair["cache_key"] + ".json"), pair)
                if row["kind"] == "generation":
                    from evaluate_heavy_preprocessing import PROMPT, validate_entries
                    endpoint, model = self.manifest["endpoints"]["generation"], self.manifest["models"]["generation"]
                    item = next((item for item in self.inputs["generation_inputs"] if generation_key(
                        endpoint, model, PROMPT, self.manifest["max_output_tokens"], item) == row["cache_key"]), None)
                    if item is None:
                        return False
                    entries, rejected = validate_entries(item, json.loads(data["raw"]))
                    if data["entries"] != entries or data["rejected"] != rejected:
                        return False
        except (ValueError, KeyError, OSError, TypeError):
            return False
        return True

    def can_request(self, kind):
        if kind == "generation" and self.scope != "full":
            raise ValueError("重度生成需要 full 范围，不能使用原文轻量范围外发")
        if not self.approved or (self.limit is not None and self.new_requests >= self.limit):
            self.missing[kind] += 1
            return False
        self.ledger.reconcile(self.validate_attempt_cache)
        return True

    def request(self, kind, key, chars, units, path, function):
        row = self.ledger.begin(kind, key, chars, units, path)
        self.new_requests += 1
        started, self.last_usage = time.perf_counter(), None
        try:
            result = function()
            row.update(seconds=time.perf_counter() - started, usage=self.last_usage,
                       usage_available=self.last_usage is not None)
            self.ledger.finish(row)
            return result
        except Exception as exc:
            row.update(seconds=time.perf_counter() - started, usage=self.last_usage,
                       usage_available=self.last_usage is not None)
            self.ledger.finish(row, exc)
            raise RuntimeError(f"{kind} 请求失败：{type(exc).__name__}；已停止且未重试") from None

    def embedding_batch(self, texts):
        endpoint, model = self.manifest["endpoints"]["embedding"], self.manifest["models"]["embedding"]
        key = embedding_key(endpoint, model, texts)
        path = self.cache / "embedding" / (key + ".npz")
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                if str(data["cache_key"].item()) != key:
                    raise ValueError("向量缓存键不符")
                return validate_vectors(data["vectors"], len(texts))
        if not self.can_request("embedding"):
            return None

        def call():
            import httpx
            from openai import OpenAI

            from env_loader import load_project_env
            from retrieval.config import embedding_api_key
            load_project_env()
            with OpenAI(api_key=embedding_api_key(), base_url=endpoint, timeout=90, max_retries=0,
                        http_client=httpx.Client(timeout=90, follow_redirects=False)) as client:
                response = client.embeddings.create(model=model, input=texts, encoding_format="float")
            self.last_usage = response.usage.model_dump() if response.usage else None
            rows = sorted(response.data, key=lambda item: item.index)
            if [item.index for item in rows] != list(range(len(texts))):
                raise ValueError("向量响应索引缺失或重复")
            vectors = validate_vectors([item.embedding for item in rows], len(texts))
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, vectors=vectors, cache_key=key)
            temporary.replace(path)
            return vectors
        return self.request("embedding", key, sum(map(len, texts)), len(texts), path, call)

    def generations(self, generate=False):
        if self.scope != "full":
            if generate:
                raise ValueError("重度生成需要 full 范围")
            return [], False
        from evaluate_heavy_preprocessing import PROMPT, validate_entries
        if hashlib.sha256(PROMPT.encode("utf-8")).hexdigest() != self.manifest["prompt_sha256"]:
            raise ValueError("生成提示与冻结摘要不符")
        endpoint, model = self.manifest["endpoints"]["generation"], self.manifest["models"]["generation"]
        output, complete = [], True
        parents = {chunk["id"]: chunk for chunk in self.inputs["chunks"]["800"]}
        parent_ids = [item["source_chunk_id"] for item in self.inputs["generation_inputs"]]
        if len(parent_ids) != len(set(parent_ids)) or set(parent_ids) != set(parents):
            raise ValueError("每个 800 字符父原块必须恰好对应一个冻结生成输入")
        for item in self.inputs["generation_inputs"]:
            if set(item) != {"source_chunk_id", "book", "chapter", "before", "source", "after"}:
                raise ValueError("生成输入只能包含父原块及邻文，不能包含评测问题或 gold")
            parent = parents[item["source_chunk_id"]]
            if item["source"] != parent["text"] or item["book"] != parent["story_id"]:
                raise ValueError("冻结生成输入的原文和上下文身份与父块不符")
            key = generation_key(endpoint, model, PROMPT, self.manifest["max_output_tokens"], item)
            path = self.cache / "generation" / (key + ".json")
            if path.exists():
                record = json.loads(path.read_text(encoding="utf-8"))
                expected, rejected = validate_entries(item, json.loads(record["raw"]))
                if record["cache_key"] != key or record["entries"] != expected or record["rejected"] != rejected:
                    raise ValueError("生成缓存与原块、提示或验证规则不符")
            elif generate and self.can_request("generation"):
                payload = json.dumps(item, ensure_ascii=False)

                def call():
                    import httpx
                    from openai import OpenAI

                    from llm.client import deepseek_api_key
                    started = time.perf_counter()
                    with OpenAI(api_key=deepseek_api_key(), base_url=endpoint, max_retries=0, timeout=120,
                                http_client=httpx.Client(timeout=120, follow_redirects=False)) as client:
                        response = client.chat.completions.create(
                            model=model, temperature=0.1, max_tokens=self.manifest["max_output_tokens"],
                            reasoning_effort="none", response_format={"type": "json_object"},
                            messages=[{"role": "system", "content": PROMPT}, {"role": "user", "content": payload}],
                        )
                    if response.choices[0].finish_reason != "stop":
                        raise ValueError("生成未正常结束，不能接受截断结果")
                    raw = response.choices[0].message.content or ""
                    self.last_usage = response.usage.model_dump() if response.usage else None
                    entries, rejected = validate_entries(item, json.loads(raw))
                    result = {"cache_key": key, "raw": raw, "entries": entries, "rejected": rejected,
                              "seconds": time.perf_counter() - started, "usage": self.last_usage}
                    write_json(path, result)
                    return result
                record = self.request("generation", key, len(PROMPT) + len(payload), 1, path, call)
            else:
                complete = False
                if not generate:
                    self.missing["generation"] += 1
                continue
            for index, entry in enumerate(record["entries"]):
                output.append(entry | {"id": f"{item['source_chunk_id']}:aux:{index}", "story_id": item["book"]})
        return output, complete

    def representations(self):
        result = {"raw" + size: chunks for size, chunks in self.inputs["chunks"].items()}
        if len(self.inputs["light_texts"]) != len(self.inputs["chunks"]["800"]):
            raise ValueError("冻结轻量表示与 800 字符原文块不对齐")
        result["light800"] = [chunk | {"text": text} for chunk, text in
                              zip(self.inputs["chunks"]["800"], self.inputs["light_texts"], strict=False)]
        result["queries"] = [query | {"text": query["question"]} for query in self.inputs["queries"]]
        entries, complete = self.generations()
        if complete:
            result["auxiliary"] = entries
        return result, complete

    def vectors(self):
        representations, heavy_complete = self.representations()
        result = {}
        for name, items in representations.items():
            parts = [self.embedding_batch([item["text"] for item in items[start:start + self.manifest["embedding_batch"]]])
                     for start in range(0, len(items), self.manifest["embedding_batch"])]
            result[name] = np.concatenate(parts) if parts and all(part is not None for part in parts) else (
                np.empty((0, 1024), dtype=np.float32) if not items else None)
        if heavy_complete:
            auxiliary = representations.pop("auxiliary")
            auxiliary_vectors = result.pop("auxiliary")
            for kind in ("facts", "questions"):
                selected = [index for index, entry in enumerate(auxiliary) if entry["kind"] == kind]
                representations[kind] = [auxiliary[index] for index in selected]
                result[kind] = auxiliary_vectors[selected] if auxiliary_vectors is not None else None
        return representations, result, heavy_complete

    def dense(self):
        representations, vectors, heavy_complete = self.vectors()
        required = {"raw500", "raw800", "raw1200", "light800", "queries"}
        if any(vectors.get(name) is None for name in required):
            raise RuntimeError("基础向量缓存不完整，不能给出检索效果")
        configurations = [name for name in self.manifest["configs"] if name != "heavy800"]
        if heavy_complete and all(vectors.get(name) is not None for name in ("facts", "questions")):
            configurations += ["heavy800"]
        indices = {name: defaultdict(list) for name in representations}
        for name, items in representations.items():
            for index, item in enumerate(items):
                indices[name][item["story_id"]].append(index)
        output = []
        for index, query in enumerate(self.inputs["queries"]):
            query_vector = vectors["queries"][index]

            def route(name):
                positions = indices[name][query["story_id"]]
                return ranked_ids([representations[name][p] for p in positions], vectors[name][positions], query_vector)
            for config in configurations:
                raw = "raw800" if config in {"light800", "heavy800"} else config
                secondary = [route("light800")] if config == "light800" else (
                    [route("facts"), route("questions")] if config == "heavy800" else [])
                ids = dense_candidates(route(raw), secondary, fetch_k=self.manifest["fetch_k"],
                                       raw_reserved=self.manifest["raw_reserved"], secondary_budget=self.manifest["secondary_budget"])
                output.append({"id": query["id"], "story_id": query["story_id"], "length_bucket": query["length_bucket"],
                               "config": config, "candidate_ids": ids})
        write_json(self.out / "dense.json", {"manifest_sha256": self.manifest_sha256, "rows": output,
                                           "heavy_complete": "heavy800" in configurations})
        return output

    def rerank_scores(self, query, chunks):
        endpoint, model = self.manifest["endpoints"]["rerank"], self.manifest["models"]["rerank"]
        pairs, scores, missing = [], {}, []
        for chunk in chunks:
            key = rerank_key(endpoint, model, query, chunk["text"])
            path = self.cache / "pairs" / (key + ".json")
            if path.exists():
                record = json.loads(path.read_text(encoding="utf-8"))
                if record["cache_key"] != key or not math.isfinite(record["score"]):
                    raise ValueError("重排成对缓存无效")
                scores[chunk["id"]] = record["score"]
            elif not any(item[0] == key for item in missing):
                missing.append((key, chunk))
            pairs.append((key, chunk["id"]))
        for start in range(0, len(missing), self.manifest["rerank_batch"]):
            batch = missing[start:start + self.manifest["rerank_batch"]]
            if not self.can_request("rerank"):
                continue
            key = digest([endpoint, model, query, [pair[0] for pair in batch]])
            path = self.cache / "rerank" / (key + ".json")

            def call():
                import httpx

                from env_loader import load_project_env
                from retrieval.config import rerank_api_key
                load_project_env()
                with httpx.Client(timeout=180, follow_redirects=False) as client:
                    response = client.post(endpoint, headers={"Authorization": "Bearer " + rerank_api_key()},
                                           json={"model": model, "query": query, "documents": [c["text"] for _, c in batch],
                                                 "top_n": len(batch), "return_documents": False})
                    response.raise_for_status()
                    response_data = response.json()
                    values = response_data["results"]
                    self.last_usage = response_data.get("usage")
                by_index = {value["index"]: value["relevance_score"] for value in values}
                if len(values) != len(batch) or set(by_index) != set(range(len(batch))):
                    raise ValueError("重排响应索引缺失或重复")
                results = [{"cache_key": pair_key, "score": float(by_index[i])} for i, (pair_key, _) in enumerate(batch)]
                if any(not math.isfinite(item["score"]) for item in results):
                    raise ValueError("重排分数不是有限数")
                write_json(path, {"cache_key": key, "pairs": results})
                for item in results:
                    write_json(self.cache / "pairs" / (item["cache_key"] + ".json"), item)
                return results
            self.request("rerank", key, sum(len(query) + len(c["text"]) for _, c in batch), len(batch), path, call)
        for key, chunk_id in pairs:
            path = self.cache / "pairs" / (key + ".json")
            if path.exists():
                record = json.loads(path.read_text(encoding="utf-8"))
                if record["cache_key"] != key or not math.isfinite(record["score"]):
                    raise ValueError("重排成对缓存无效")
                scores[chunk_id] = record["score"]
        return scores if len(scores) == len(chunks) else None

    def validate_rows(self, rows):
        queries = {q["id"]: q for q in self.inputs["queries"]}
        if not queries or len(queries) != len(self.inputs["queries"]):
            raise ValueError("冻结题目为空或 ID 重复")
        grouped = defaultdict(set)
        allowed = set(self.manifest["configs"])
        required = allowed - {"heavy800"}
        for row in rows:
            config, qid = row["config"], row["id"]
            if config not in allowed or qid not in queries or qid in grouped[config]:
                raise ValueError("阶段结果包含未知方案、题目或重复的同方案题目")
            if any(row[key] != queries[qid][key] for key in ("story_id", "length_bucket")):
                raise ValueError("阶段结果的题目上下文或长度档不符")
            grouped[config].add(qid)
        if not required.issubset(grouped) or any(ids != set(queries) for ids in grouped.values()):
            raise ValueError("各参与方案必须包含冻结全集的同一批题目，不能报告部分结果")
        chunks = {c["id"]: c for values in self.inputs["chunks"].values() for c in values}
        for row in rows:
            expected_size = row["config"].removeprefix("raw") if row["config"].startswith("raw") else "800"
            allowed_ids = {c["id"] for c in self.inputs["chunks"][expected_size] if c["story_id"] == row["story_id"]}
            ids = row["candidate_ids"]
            if len(set(ids)) != len(ids) or set(ids) - allowed_ids or len(ids) != min(self.manifest["fetch_k"], len(allowed_ids)):
                raise ValueError("候选包含重复块、错误上下文、分块大小或超出预算")
            scores = row.get("scores")
            if scores is not None and (set(scores) != set(ids) or any(not math.isfinite(v) for v in scores.values())):
                raise ValueError("重排分数缺失、重复或不是有限值")
        return chunks

    def rerank(self):
        dense = json.loads((self.out / "dense.json").read_text(encoding="utf-8"))
        if dense["manifest_sha256"] != self.manifest_sha256:
            raise ValueError("候选池不属于当前冻结清单")
        self.validate_rows(dense["rows"])
        queries = {q["id"]: q for q in self.inputs["queries"]}
        chunks = {c["id"]: c for values in self.inputs["chunks"].values() for c in values}
        rows = []
        for row in dense["rows"]:
            scores = self.rerank_scores(queries[row["id"]]["question"], [chunks[key] for key in row["candidate_ids"]])
            rows.append(row | {"scores": scores, "complete": scores is not None})
        write_json(self.out / "rerank.json", {"manifest_sha256": self.manifest_sha256, "rows": rows})
        return rows

    def evaluate(self):
        from evaluate_public_story_lexical import budget_chunks, cluster_comparison, evidence_measure
        result = json.loads((self.out / "rerank.json").read_text(encoding="utf-8"))
        if result["manifest_sha256"] != self.manifest_sha256 or any(not row["complete"] for row in result["rows"]):
            raise RuntimeError("重排不完整或清单不符，不能给出效果指标")
        self.validate_rows(result["rows"])
        gold = {q["id"]: q for q in self.gold}
        chunks = {c["id"]: c for values in self.inputs["chunks"].values() for c in values}
        rows = []
        for row in result["rows"]:
            pool = [chunks[key] for key in row["candidate_ids"]]
            ordered = sorted(pool, key=lambda chunk: (-row["scores"][chunk["id"]], chunk["id"]))
            filtered = [chunk for chunk in ordered if row["scores"][chunk["id"]] >= 0]
            stages = {"dense_pool": pool, "rerank_input": pool, "rerank_output": ordered,
                      "threshold_output": filtered, "top10": filtered[:10],
                      "body4k": budget_chunks(filtered, 4000), "body8k": budget_chunks(filtered, 8000)}
            rows.append({key: row[key] for key in ("id", "story_id", "length_bucket", "config")} | {
                "stages": {name: {"chunk_ids": [c["id"] for c in members],
                                  "body_chars": sum(len(c["text"]) for c in members),
                                  **evidence_measure(gold[row["id"]], members)} for name, members in stages.items()}})
        by_config = defaultdict(list)
        for row in rows:
            by_config[row["config"]].append(row)
        summaries, comparisons = {}, {}
        for config, members in by_config.items():
            summaries[config] = {}
            buckets = {"all": members} | {bucket: [r for r in members if r["length_bucket"] == bucket]
                                          for bucket in sorted({r["length_bucket"] for r in members})}
            for bucket, selected in buckets.items():
                summary = {"questions": len(selected), "contexts": len({r["story_id"] for r in selected})}
                for stage in selected[0]["stages"]:
                    summary[stage] = {}
                    for metric in ("coverage", "any", "full"):
                        values = defaultdict(list)
                        for row in selected:
                            values[row["story_id"]].append(row["stages"][stage][metric])
                        summary[stage][metric] = {"micro": statistics.mean(v for group in values.values() for v in group),
                                                  "macro": statistics.mean(statistics.mean(group) for group in values.values())}
                summaries[config][bucket] = summary
            if config != "raw800":
                comparisons[config] = []
                for stage in ("body4k", "body8k"):
                    for metric in ("coverage", "full"):
                        def flattened(records):
                            return [{key: r[key] for key in ("id", "story_id", "length_bucket")} |
                                    {"value": r["stages"][stage][metric]} for r in records]
                        comparison = cluster_comparison(flattened(by_config["raw800"]), flattened(members), "value")
                        comparison["metric"] = stage + "_" + metric
                        comparisons[config].append(comparison)
        write_json(self.out / "results.json", {"manifest_sha256": self.manifest_sha256, "rows": rows,
                                               "summaries": summaries, "comparisons": comparisons,
                                               "ledger_totals": self.ledger.totals()})
        return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("embed", "generate", "dense", "rerank", "evaluate"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--approved-manifest-sha256")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--scope", choices=("raw-light", "full"), default="raw-light")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 0:
        parser.error("--limit 必须非负")
    run = ModelRun(args.out, args.approved_manifest_sha256, args.limit, args.scope)
    if args.phase in {"dense", "evaluate"}:
        run.approved = False
    if args.phase == "embed":
        run.vectors()
    elif args.phase == "generate":
        run.generations(generate=True)
    else:
        getattr(run, args.phase)()
    print(json.dumps({"phase": args.phase, "new_requests": run.new_requests, "missing": dict(run.missing),
                      "ledger_totals": run.ledger.totals()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
