"""冻结991题模型对照及服务预算；此脚本只读本地数据，不调用模型。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval" / "runners"))

OUT = ROOT / "eval/experiments/public_story_models"
DATA = ROOT / "eval/datasets/storyrag_public_benchmarks/clongeval"
SIZES = (500, 800, 1200)
CONFIGS = ("raw500", "raw800", "raw1200", "light800", "heavy800")


def digest_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def budget_for(inputs, prompt, *, include_heavy=True):
    """上限按全量成功运行计算；缓存复用只能减少实际外发。"""
    counts = Counter()
    for rows in inputs["chunks"].values():
        counts["embedding_inputs"] += len(rows)
        counts["embedding_chars"] += sum(len(row["text"]) for row in rows)
        counts["embedding_requests"] += math.ceil(len(rows) / 16)
    light = inputs["light_texts"]
    counts["embedding_inputs"] += len(light) + len(inputs["queries"])
    counts["embedding_chars"] += sum(map(len, light)) + sum(len(q["question"]) for q in inputs["queries"])
    counts["embedding_requests"] += math.ceil(len(light) / 16) + math.ceil(len(inputs["queries"]) / 16)
    # 每块最多3条120字符事实、2条60字符问题；全部保留时仍受总上限约束。
    count800 = len(inputs["chunks"]["800"])
    if include_heavy:
        counts["embedding_inputs"] += 5 * count800
        counts["embedding_chars"] += 480 * count800
        counts["embedding_requests"] += math.ceil(5 * count800 / 16)
    lengths = {}
    for size, rows in inputs["chunks"].items():
        grouped = {}
        for row in rows:
            grouped.setdefault(row["story_id"], []).append(len(row["text"]))
        lengths[size] = grouped
    for q in inputs["queries"]:
        for config in CONFIGS if include_heavy else CONFIGS[:-1]:
            size = config.removeprefix("raw") if config.startswith("raw") else "800"
            # 同一问题多个方案可能共用重排缓存，清单仍保守按五组分别收费。
            source_lengths = sorted(lengths[size][q["story_id"]], reverse=True)[:56]
            counts["rerank_pairs"] += len(source_lengths)
            counts["rerank_chars"] += sum(source_lengths) + len(source_lengths) * len(q["question"])
            counts["rerank_requests"] += math.ceil(len(source_lengths) / 56)
    counts["generation_requests"] = len(inputs["generation_inputs"]) if include_heavy else 0
    counts["generation_chars"] = (sum(len(prompt) + len(json.dumps(item, ensure_ascii=False))
                                     for item in inputs["generation_inputs"]) if include_heavy else 0)
    return dict(counts)


def freeze():
    from evaluate_heavy_preprocessing import MAX_OUTPUT, PROMPT
    from evaluate_public_story_lexical import chunks_for, light_text

    from llm.client import deepseek_api_base, normalize_deepseek_model
    from preprocessing.enrichment import deepseek_preprocess_model

    if (OUT / "attempts.json").exists():
        raise ValueError("已有模型尝试记录，不覆盖已冻结输入与预算")
    question_path = DATA / "questions/CLongEval-LStQA-full.json"
    gold = json.loads(question_path.read_text(encoding="utf-8"))
    questions = gold["questions"]
    docs = json.loads((DATA / "documents.json").read_text(encoding="utf-8"))
    if len(questions) != 991 or len(docs) != 200:
        raise ValueError("本轮固定为991题、200个context，规模改变须另建实验")
    chunks = {str(size): [] for size in SIZES}
    generation, light, sources = [], [], []
    seen_stories = set()
    for doc in sorted(docs, key=lambda row: row["story_id"]):
        story = doc["story_id"]
        if story in seen_stories:
            raise ValueError("重复context ID")
        seen_stories.add(story)
        path = DATA / "docs/CLongEval-LStQA-full" / (story + ".txt")
        text = path.read_text(encoding="utf-8")
        sources.append({"story_id": story, "sha256": digest_file(path), "chars": len(text)})
        for size in SIZES:
            rows = chunks_for(text, size, overlap=120)
            for row in rows:
                row.update(id=f"{story}-{size}-{row['id']}", story_id=story)
                if text[row["char_start"]:row["char_end"]] != row["text"]:
                    raise ValueError("分块不再是原文连续切片")
            chunks[str(size)].extend(rows)
            if size == 800:
                for row in rows:
                    lo, hi = row["char_start"], row["char_end"]
                    light.append(light_text(row, text))
                    generation.append({"source_chunk_id": row["id"], "book": story, "chapter": "",
                                       "before": text[max(0, lo - 200):lo], "source": row["text"],
                                       "after": text[hi:hi + 200]})
    queries = []
    seen_questions = set()
    for q in sorted(questions, key=lambda row: row["id"]):
        if q["id"] in seen_questions or q["story_id"] not in seen_stories or not q["gold_evidence_sets"]:
            raise ValueError("题目ID、正文或gold证据不完整")
        seen_questions.add(q["id"])
        queries.append({key: q[key] for key in ("id", "story_id", "length_bucket", "question")})
    inputs = {"chunks": chunks, "queries": queries, "generation_inputs": generation, "light_texts": light}
    write_json(OUT / "inputs.json", inputs)
    write_json(OUT / "gold.json", gold)
    endpoint = deepseek_api_base().rstrip("/")
    if endpoint not in ("https://api.deepseek.com", "https://api.deepseek.com/v1"):
        raise ValueError("本轮仅使用DeepSeek官方接口")
    manifest = {"dataset": "CLongEval-LStQA", "questions": len(queries), "contexts": len(docs),
                "sources": sources, "question_source_sha256": digest_file(question_path),
                "inputs_sha256": digest_file(OUT / "inputs.json"), "gold_sha256": digest_file(OUT / "gold.json"),
                "configs": list(CONFIGS), "chunks": {size: len(rows) for size, rows in chunks.items()},
                "endpoints": {"embedding": "https://api.siliconflow.cn/v1",
                              "rerank": "https://api.siliconflow.cn/v1/rerank", "generation": endpoint},
                "models": {"embedding": "BAAI/bge-m3", "rerank": "BAAI/bge-reranker-v2-m3",
                           "generation": normalize_deepseek_model(deepseek_preprocess_model())},
                "max_budget": budget_for(inputs, PROMPT), "max_output_tokens": MAX_OUTPUT,
                "scope_budgets": {"raw-light": budget_for(inputs, PROMPT, include_heavy=False),
                                  "full": budget_for(inputs, PROMPT)},
                "prompt_sha256": hashlib.sha256(PROMPT.encode("utf-8")).hexdigest(),
                "fetch_k": 56, "raw_reserved": 40, "secondary_budget": 16,
                "embedding_batch": 16, "rerank_batch": 56, "overlap": 120,
                "ranking": "故事内精确余弦召回；候选56；仅原文重排；关键词优先关闭；阈值0",
                "light": "核心块前后各200字符原文邻文，仅用于检索表示；原文40加辅助16，证据与输出仍映射核心块",
                "heavy": "每800块最多3条事实句及2条生成问题，逐字证据核验，独立索引映射父原文",
                "query_policy": "原始官方问题；各组共用查询向量；无查询LLM增强",
                "output_policy": "4K/8K正文字符预算从排序后全部候选依次取完整块；遇到放不下的下一块停止；重叠仍收费",
                "gold_policy": "gold和答案只在评分使用，未进入任何模型输入；按替代证据组的区间并集评分",
                "statistics": "按context整组、长度档内分层的配对bootstrap10000次；微平均与context宏平均分别报告；四个预定比较Bonferroni校正",
                "primary": "8K正文预算gold字符覆盖比例；完整覆盖率为退化检查，4K为次指标；不是回答准确率",
                "minimum_useful_gain": 0.02, "heavy_decision": "8K字符覆盖宏平均增益至少2个百分点且校正CI下界>0，完整覆盖不下降；否则不扩大该重度方案成本",
                "held_out_claim": False, "answer_model_requests": 0,
                "failure_policy": "首次失败或缺缓存停止相关阶段，不自动重试，不将降级结果计为有效效果",
                "new_model_api_calls": 0}
    write_json(OUT / "manifest.json", manifest)
    budget = manifest["max_budget"]
    first = manifest["scope_budgets"]["raw-light"]
    report = f"""# 991题模型对照的冻结输入与调用预算

原文500/800/1200、轻量800、重度800，共五组。题目991，context200。
原文块数：{manifest['chunks']}。重度生成不读取评测问题或答案。

| 服务 | 模型 | 请求上限 | 文本/对数上限 | 输入字符上限 |
|---|---|---:|---:|---:|
| SiliconFlow embedding | BGE-M3 | {budget['embedding_requests']:,} | {budget['embedding_inputs']:,}条 | {budget['embedding_chars']:,} |
| SiliconFlow rerank | BGE-reranker-v2-m3 | {budget['rerank_requests']:,} | {budget['rerank_pairs']:,}对 | {budget['rerank_chars']:,} |
| 官方DeepSeek文档生成 | {manifest['models']['generation']} | {budget['generation_requests']:,} | 同左 | {budget['generation_chars']:,} |

生成每次输出最多{MAX_OUTPUT} tokens，总输出上限{budget['generation_requests'] * MAX_OUTPUT:,} tokens。
字符按实际文本计算：embedding按输入文本；rerank按每对原文和重复查询；生成包括固定系统提示及JSON用户文本。
这是全部五组的保守上限；共用向量、重排对和已保存生成缓存可减少调用。
缓存命中不发送，失败也占预算，达到上限停止，失败不自动重试。
回答生成调用为0。本轮先检索消融，不能把这些覆盖指标称为回答准确率。

重度有独立生成成本，可以先完成原文和轻量对照，再执行重度。
仅先执行原文和轻量时，上限为embedding {first['embedding_inputs']:,}条/{first['embedding_chars']:,}字符，
rerank {first['rerank_pairs']:,}对/{first['rerank_chars']:,}字符，DeepSeek文档生成0次。
重度方案事先冻结2个百分点实际收益门槛；按context聚类配对区间判断，不能事后挑题。
991题目前作为公开开发评测；没有把长度档冒充留出划分。

实际模型执行需要本轮新增服务输入范围的授权；旧两部书的49题授权不覆盖上述全文。
manifest SHA256：`{digest_file(OUT / 'manifest.json')}`。
"""
    (OUT / "preparation_report.md").write_text(report, encoding="utf-8")
    print(json.dumps({"questions": len(queries), "contexts": len(docs), "chunks": manifest["chunks"],
                      "max_budget": budget, "model": manifest["models"]["generation"],
                      "manifest_sha256": digest_file(OUT / "manifest.json")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    freeze()
