"""冻结991题四组回答输入；只准备本地文件，不调用回答服务。"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval" / "runners"))

OUT = ROOT / "eval/experiments/public_story_answers"
CONTEXTS = ROOT / "eval/experiments/public_story_contexts/contexts.json"
GOLD = ROOT / "eval/experiments/public_story_models/gold.json"
CONFIGS = ("baseline8k", "candidate8k", "candidate12k", "candidate16k")
ENDPOINT = "https://api.deepseek.com"
MODEL = "deepseek-flash"
PARAMS = {"temperature": 0.1, "max_tokens": 2048, "reasoning_effort": "none",
          "response_format": {"type": "json_object"}}
EXPECTED_QUESTIONS = 991
EXPECTED_CONTEXTS = 200
MAX_ATTEMPTS = 3964


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def freeze_json(path, value):
    """相同冻结内容可重复准备，输入变化必须另建实验目录。"""
    if Path(path).exists() and json.loads(Path(path).read_text(encoding="utf-8")) != value:
        raise ValueError("已冻结文件内容变化，不能覆盖；请使用新的实验目录")
    write_json(path, value)


def answer_key(messages, *, endpoint=ENDPOINT, model=MODEL, params=None):
    return digest([endpoint, model, messages, PARAMS if params is None else params])


def input_characters(messages):
    """准确统计实际发送给模型的各消息content字符，JSON字段名不冒充正文。"""
    return sum(len(message["content"]) for message in messages)


def validate_segments(row, sources):
    text = sources[row["story_id"]]
    pieces, intervals = [], []
    for segment in row["segments"]:
        lo, hi = segment["char_start"], segment["char_end"]
        if type(lo) is not int or type(hi) is not int or not 0 <= lo < hi <= len(text):
            raise ValueError("上下文片段原文坐标无效")
        intervals.append((lo, hi))
        pieces.append(text[lo:hi])
    # 模型呈现保持冻结的相关性次序；只按坐标副本检查重复收费。
    ordered = sorted(intervals)
    if row.get("mode") != "baseline" and any(lo < previous_end for (_, previous_end), (lo, _) in zip(ordered, ordered[1:], strict=False)):
        raise ValueError("去重上下文片段发生原文区间重叠")
    if sum(map(len, pieces)) != row["actual_body_chars"] or row["actual_body_chars"] > row["budget"]:
        raise ValueError("片段字符数与冻结正文预算不一致")
    return pieces


def freeze(contexts_path=CONTEXTS, out=OUT, gold_path=GOLD):
    from evaluate_public_story_contexts import render_context
    # 直接加载原应用的纯提示模块，避免llm包初始化读取服务密钥。
    spec = importlib.util.spec_from_file_location("public_story_answer_prompts", ROOT / "llm/prompts.py")
    prompts = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prompts)
    build_answer_messages = prompts.build_answer_messages

    contexts_path, gold_path, out = Path(contexts_path), Path(gold_path), Path(out)
    contexts = json.loads(contexts_path.read_text(encoding="utf-8"))
    gold = json.loads(gold_path.read_text(encoding="utf-8"))
    questions = gold["questions"]
    by_id = {q["id"]: q for q in questions}
    if len(by_id) != len(questions) or len(questions) != EXPECTED_QUESTIONS:
        raise ValueError("回答对照必须冻结全部991个唯一题目")
    if len({q["story_id"] for q in questions}) != EXPECTED_CONTEXTS:
        raise ValueError("回答对照必须覆盖200个context")
    if contexts.get("complete") is not True or not contexts.get("candidate"):
        raise ValueError("上下文对照未完整完成或候选未冻结，不能准备回答输入")
    candidate, sources = contexts["candidate"], contexts["sources"]
    selectors = {"baseline8k": ("raw800", "neighbors", 8000),
                 **{label: (candidate["config"], candidate["mode"], budget)
                    for label, budget in zip(CONFIGS[1:], (8000, 12000, 16000), strict=False)}}
    indexed = {}
    for row in contexts["rows"]:
        key = (row["id"], row["config"], row["mode"], row["budget"])
        if key in indexed:
            raise ValueError("上下文产物存在重复题目/方案/预算")
        indexed[key] = row
    rows = []
    for qid, q in sorted(by_id.items()):
        for config in CONFIGS:
            selected = indexed.get((qid, *selectors[config]))
            if selected is None or any(selected[k] != q[k] for k in ("story_id", "length_bucket")):
                raise ValueError("四组上下文必须覆盖全部同一题目及其正确story")
            validate_segments(selected, sources)
            context_text = render_context(selected, sources)
            messages = build_answer_messages(context_text=context_text, question=q["question"])
            segments = [{"char_start": s["char_start"], "char_end": s["char_end"],
                         "text": sources[q["story_id"]][s["char_start"]:s["char_end"]],
                         "member_ids": s.get("member_ids", [])} for s in selected["segments"]]
            # 只复制实际请求与来源定位字段，参考答案和gold统计留在独立评分文件。
            rows.append({"id": qid, "story_id": q["story_id"], "length_bucket": q["length_bucket"],
                         "config": config, "question": q["question"], "budget": selectors[config][2],
                         "source_config": selectors[config][0], "source_mode": selectors[config][1],
                         "context_text": context_text, "actual_body_chars": selected["actual_body_chars"],
                         "segments": segments, "messages": messages, "cache_key": answer_key(messages),
                         "input_chars": input_characters(messages)})
    inputs = {"rows": rows}
    freeze_json(out / "inputs.json", inputs)
    freeze_json(out / "gold.json", gold)
    unique = {row["cache_key"]: row for row in rows}
    manifest = {"dataset": "CLongEval-LStQA", "questions": EXPECTED_QUESTIONS,
                "contexts": EXPECTED_CONTEXTS, "configs": list(CONFIGS),
                "selectors": {label: list(selector) for label, selector in selectors.items()},
                "source_contexts_sha256": file_sha256(contexts_path),
                "source_retrieval_manifest_sha256": contexts["source_manifest_sha256"],
                "inputs_sha256": file_sha256(out / "inputs.json"), "gold_sha256": file_sha256(out / "gold.json"),
                "endpoint": ENDPOINT, "model": MODEL, "params": PARAMS, "logical_answers": len(rows),
                "unique_payloads": len(unique), "max_attempts": MAX_ATTEMPTS,
                "max_requests": len(unique), "max_input_chars": sum(r["input_chars"] for r in unique.values()),
                "logical_input_chars": sum(r["input_chars"] for r in rows),
                "max_output_tokens_per_request": 2048, "max_output_tokens_total": len(unique) * 2048,
                "conservative_output_tokens_total": MAX_ATTEMPTS * 2048,
                "question_counts_by_bucket": dict(Counter(q["length_bucket"] for q in questions)),
                "primary": "core_correct_and_supported", "primary_scoring": "独立盲审核心正确且获原文支持，未评分前不推断",
                "secondary": "最终交付答案的官方CLongEval qa_f1_zh_score；原模型答案F1仅诊断；引用来源坐标与应用grounding；适当拒答",
                "official_metric_url": "https://github.com/zexuanqiu/CLongEval/blob/81ba789bdbf83b88579c0a0ae780fa04090899cd/metrics.py",
                "official_metric_commit": "81ba789bdbf83b88579c0a0ae780fa04090899cd",
                "official_metric_sha256": "fd452104c6a70e03e5e03116e4f542976375cad47f6e34269866b4c606f15c05",
                "jieba_version": "0.42.1",
                "candidate_selection": "现有991题上的离线上下文对照筛选，不声称独立留出验证",
                "gold_enters_api": False, "document_generation_requests": 0,
                "grounding_rule": "复用原应用enforce_grounding，不新增阻断；跨不连续片段的拼接引用额外坐标审计判false",
                "embedding_requests": 0, "rerank_requests": 0,
                "failure_policy": "失败立即停止；SDK及应用重试为0；失败/中断同样占用额度",
                "cache_policy": "endpoint/model/完整messages/全部params哈希，相同payload只请求一次",
                "authorization": "pending", "new_api_calls": 0}
    freeze_json(out / "manifest.json", manifest)
    manifest_sha = file_sha256(out / "manifest.json")
    if not (out / "approval.json").exists():
        write_json(out / "approval.json", {"approved": False, "manifest_sha256": manifest_sha,
                                           "scope": "pending_new_answer_range"})
    report = f"""# 991题四组回答对照冻结清单

全部991题、200个context，四组共{len(rows)}个逻辑回答。正式邻文意图基线为raw800/neighbors/8K；
候选{candidate['config']}/{candidate['mode']}分别使用8K、12K、16K正文预算。
选块来自既有离线对照，gold和官方答案只保留本地评分，不传入任何回答请求。

目的地：{ENDPOINT}；模型：{MODEL}；temperature=0.1、max_tokens=2048、reasoning_effort=none。
实际唯一payload：{len(unique):,}；缓存相同输入复用。回答请求上限{len(unique):,}，保守上限3964次。
完整消息正文输入字符合计：{manifest['max_input_chars']:,}；未去重四组合计：{manifest['logical_input_chars']:,}。
累计输出上限：{manifest['max_output_tokens_total']:,} tokens；每次最多2048；保守3964次上限8,118,272。
新增embedding、rerank、文档LLM处理请求均为0。失败即停、不自动重试；授权前默认只读缓存。

主指标core_correct_and_supported由独立盲审确定；自动F1或通过引用校验不能冒充该主指标。
官方中文qa_f1使用jieba分词、官方首行/“问题：”截断规则，保留原代码逻辑；缺依赖即停止评分。
F1按最终交付response.answer计算，guard前model_answer另列诊断。原应用guard可能接受跨不连续片段拼接的引用，
额外本地原文坐标审计会记source_locations_valid=false；本轮保持原交付规则，不新增阻断。
盲审核心正确且有据、引用支持答案、引用来源有效分别统计，不能把guard放行当作证据有效。
筛选与回答使用同一991题，不声称留出泛化效果。

manifest SHA256：`{manifest_sha}`。
"""
    (out / "preparation_report.md").write_text(report, encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contexts", type=Path, default=CONTEXTS)
    parser.add_argument("--gold", type=Path, default=GOLD)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    manifest = freeze(args.contexts, args.out, args.gold)
    print(json.dumps({k: manifest[k] for k in ("questions", "contexts", "unique_payloads", "max_input_chars")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
