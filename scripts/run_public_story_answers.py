"""公开故事回答对照：默认只读缓存；完整回答后本地F1及盲审导出。"""

from __future__ import annotations

import argparse
import importlib
import json
import re
import statistics
import string
import sys
import time
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_public_story_answer_run import (
    CONFIGS, ENDPOINT, EXPECTED_CONTEXTS, EXPECTED_QUESTIONS, MAX_ATTEMPTS, MODEL, OUT, PARAMS,
    answer_key, digest, file_sha256, input_characters, write_json,
)


def normalize_zh_answer(s):
    """官方CLongEval逻辑：小写、去中英标点和空白。"""
    def white_space_fix(text):
        return "".join(text.split())
    def remove_punc(text):
        cn_punctuation = "！？｡。＂＃＄％＆＇（）＊＋，－／：；＜＝＞＠［＼］＾＿｀｛｜｝～｟｠｢｣､、〃》「」『』【】〔〕〖〗〘〙〚〛〜〝〞〟〰〾〿–—‘’‛“”„‟…‧﹏."
        all_punctuation = set(string.punctuation + cn_punctuation)
        return "".join(ch for ch in text if ch not in all_punctuation)
    def lower(text):
        return text.lower()
    return white_space_fix(remove_punc(lower(s)))


def f1_score(prediction, ground_truth, **kwargs):
    common = Counter(prediction) & Counter(ground_truth)
    num_same = sum(common.values())
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(prediction)
    recall = 1.0 * num_same / len(ground_truth)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1


def qa_f1_zh_score(prediction, ground_truth):
    """CLongEval官方metrics.py的原样评分逻辑，只导入本任务所需jieba。"""
    import jieba
    prediction = prediction.strip()
    if "\n" in prediction:
        prediction = prediction.split("\n")[0]
    if "问题：" in prediction:
        pos_idx = prediction.find("问题：")
        prediction = prediction[:pos_idx]
    prediction_tokens = list(jieba.cut(prediction, cut_all=False))
    ground_truth_tokens = list(jieba.cut(ground_truth, cut_all=False))
    prediction_tokens = [normalize_zh_answer(token) for token in prediction_tokens]
    ground_truth_tokens = [normalize_zh_answer(token) for token in ground_truth_tokens]
    prediction_tokens = [token for token in prediction_tokens if len(token) > 0]
    ground_truth_tokens = [token for token in ground_truth_tokens if len(token) > 0]
    return f1_score(prediction_tokens, ground_truth_tokens)


@cache
def grounding_modules():
    """复用原应用纯schema/grounding，缓存只读时不初始化LLM服务或读取密钥。"""
    name = "_public_story_answer_llm"
    package = ModuleType(name)
    package.__path__ = [str(Path(__file__).resolve().parents[1] / "llm")]
    sys.modules[name] = package
    return (importlib.import_module(name + ".schemas"), importlib.import_module(name + ".validation"))


def quote_locations(response, item):
    """逐条引用回到具体原文片段坐标，不能跨不连续来源拼接引用。"""
    _, validation = grounding_modules()
    PUNCTUATION_TRANSLATION, normalize_text = validation.PUNCTUATION_TRANSLATION, validation.normalize_text
    result = []
    for quote in response["evidence_quotes"]:
        needle = normalize_text(quote)
        if len(needle) >= 2 and needle[0] == needle[-1] and needle[0] in {'"', "'"}:
            needle = needle[1:-1]
        found = []
        for segment in item["segments"]:
            normalized, positions = [], []
            for index, char in enumerate(segment["text"]):
                translated = char.translate(PUNCTUATION_TRANSLATION)
                if not translated.isspace():
                    normalized.append(translated)
                    positions.append(index)
            text, cursor = "".join(normalized), 0
            while needle and (start := text.find(needle, cursor)) >= 0:
                found.append({"story_id": item["story_id"],
                              "char_start": segment["char_start"] + positions[start],
                              "char_end": segment["char_start"] + positions[start + len(needle) - 1] + 1})
                cursor = start + 1
        result.append({"quote": quote, "locations": found})
    return result


def parse_response(raw, item):
    schemas, validation = grounding_modules()
    clean = re.sub(r"^```json\s*|```$", "", raw.strip(), flags=re.IGNORECASE).strip()
    # 原应用先直接校验JSON；所需字段修正保持其已有fallback逻辑。
    try:
        parsed = schemas.ServiceResponse.model_validate_json(clean)
    except Exception:
        payload = dict(json.loads(clean))
        if payload.get("premise_correction") is None:
            payload["premise_correction"] = ""
        if "evidence_quotes" in payload and not isinstance(payload["evidence_quotes"], list):
            value = payload["evidence_quotes"]
            payload["evidence_quotes"] = [] if value is None else [str(value)]
        parsed = schemas.ServiceResponse.model_validate(payload)
    model_answer = parsed.answer
    grounded = validation.enforce_grounding(parsed, item["messages"], allow_open_ended=False)
    phone = re.compile(r"(1[3-9]\d)\d{4}(\d{4})")
    grounded.answer = phone.sub(r"\1****\2", grounded.answer)
    grounded.premise_correction = phone.sub(r"\1****\2", grounded.premise_correction)
    response = grounded.model_dump()
    locations = quote_locations(response, item)
    return {"response": response, "model_answer": model_answer, "quote_locations": locations,
            "source_locations_valid": (all(row["locations"] for row in locations) if locations else
                                       response["is_blocked"] or response["answer_mode"] == "insufficient")}


class AnswerRun:
    def __init__(self, out=OUT, approved_manifest_sha256=None, limit=None):
        self.out = Path(out).resolve()
        if not self.out.is_relative_to(ROOT.resolve()):
            raise ValueError("回答实验目录必须位于项目内")
        self.manifest_sha256 = file_sha256(self.out / "manifest.json")
        self.manifest = json.loads((self.out / "manifest.json").read_text(encoding="utf-8"))
        if approved_manifest_sha256 and approved_manifest_sha256 != self.manifest_sha256:
            raise ValueError("授权清单摘要不符")
        self.approved = approved_manifest_sha256 == self.manifest_sha256
        if any(self.manifest[k] != expected for k, expected in
               (("endpoint", ENDPOINT), ("model", MODEL), ("params", PARAMS), ("configs", list(CONFIGS)))):
            raise ValueError("目的地、模型、参数或四组不符合冻结范围")
        for name in ("inputs", "gold"):
            if file_sha256(self.out / (name + ".json")) != self.manifest[name + "_sha256"]:
                raise ValueError("冻结输入或gold文件摘要不符")
        self.rows = json.loads((self.out / "inputs.json").read_text(encoding="utf-8"))["rows"]
        self.gold = json.loads((self.out / "gold.json").read_text(encoding="utf-8"))["questions"]
        self.validate_population()
        self.limit, self.new_requests = limit, 0
        self.cache = self.out / "cache"
        self.ledger_path = self.out / "attempts.json"
        self.ledger = json.loads(self.ledger_path.read_text(encoding="utf-8")) if self.ledger_path.exists() else {
            "manifest_sha256": self.manifest_sha256, "attempts": []}
        if self.ledger["manifest_sha256"] != self.manifest_sha256:
            raise ValueError("回答账本不属于当前冻结清单")

    def validate_population(self):
        gold = {q["id"]: q for q in self.gold}
        if len(gold) != len(self.gold) or len(gold) != EXPECTED_QUESTIONS or len({q["story_id"] for q in self.gold}) != EXPECTED_CONTEXTS:
            raise ValueError("必须包含全部991个唯一题目及200个context")
        grouped, keys = defaultdict(set), set()
        for row in self.rows:
            if row["config"] not in CONFIGS or row["id"] not in gold or row["id"] in grouped[row["config"]]:
                raise ValueError("回答四组出现未知题目或重复题目")
            grouped[row["config"]].add(row["id"])
            if any(row[k] != gold[row["id"]][k] for k in ("story_id", "length_bucket", "question")):
                raise ValueError("回答问题、story或长度档发生变化")
            if row["cache_key"] != answer_key(row["messages"]) or row["input_chars"] != input_characters(row["messages"]):
                raise ValueError("完整消息、参数缓存键或字符数不符")
            keys.add(row["cache_key"])
        if set(grouped) != set(CONFIGS) or any(ids != set(gold) for ids in grouped.values()):
            raise ValueError("四组必须覆盖同一批全部991题")
        unique = {row["cache_key"]: row for row in self.rows}
        if len(keys) != self.manifest["unique_payloads"] or self.manifest["max_requests"] != len(keys) or len(self.rows) != self.manifest["logical_answers"]:
            raise ValueError("实际唯一payload或逻辑回答数与冻结清单不符")
        if self.manifest["max_attempts"] != MAX_ATTEMPTS or len(self.rows) > MAX_ATTEMPTS:
            raise ValueError("回答次数不能超过3964")
        if sum(r["input_chars"] for r in unique.values()) != self.manifest["max_input_chars"]:
            raise ValueError("完整输入字符预算不符")
        if self.manifest["logical_input_chars"] != sum(r["input_chars"] for r in self.rows) or any(
            self.manifest[k] != expected for k, expected in (
                ("questions", EXPECTED_QUESTIONS), ("contexts", EXPECTED_CONTEXTS),
                ("max_output_tokens_per_request", PARAMS["max_tokens"]),
                ("max_output_tokens_total", len(keys) * PARAMS["max_tokens"]),
                ("conservative_output_tokens_total", MAX_ATTEMPTS * PARAMS["max_tokens"]),
            )
        ):
            raise ValueError("题量、完整输入或输出token预算与实际payload不符")

    def read_cache(self, item):
        path = self.cache / (item["cache_key"] + ".json")
        if not path.exists():
            return None
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["cache_key"] != item["cache_key"] or record["finish_reason"] != "stop":
            raise ValueError("回答缓存键或完成状态无效")
        expected = parse_response(record["raw_content"], item)
        if any(record[k] != expected[k] for k in ("response", "model_answer")):
            raise ValueError("回答缓存与原始模型输出或grounding不符")
        return record

    def begin(self, item):
        if not self.approved:
            raise ValueError("默认只读缓存，缺少匹配清单授权")
        attempts = self.ledger["attempts"]
        if any(row["status"] != "complete" for row in attempts):
            raise RuntimeError("已有失败或中断请求，停止且不自动重试")
        if any(row["cache_key"] == item["cache_key"] for row in attempts):
            raise RuntimeError("已尝试的回答缺少有效缓存，不能重复外发")
        if len(attempts) + 1 > min(self.manifest["max_requests"], MAX_ATTEMPTS) or sum(r["input_chars"] for r in attempts) + item["input_chars"] > self.manifest["max_input_chars"]:
            raise RuntimeError("下一请求将超过冻结调用次数或完整输入字符预算")
        row = {"cache_key": item["cache_key"], "input_chars": item["input_chars"], "status": "pending"}
        attempts.append(row)
        write_json(self.ledger_path, self.ledger)
        return row

    def request(self, item):
        row = self.begin(item)
        self.new_requests += 1
        started = time.perf_counter()
        try:
            # 仅匹配授权后才读取密钥、创建客户端；默认模式绝不进入此分支。
            import httpx
            from openai import OpenAI
            from llm.client import deepseek_api_key
            with OpenAI(api_key=deepseek_api_key(), base_url=ENDPOINT, max_retries=0, timeout=120,
                        http_client=httpx.Client(timeout=120, follow_redirects=False)) as client:
                output = client.chat.completions.create(model=MODEL, messages=item["messages"], **PARAMS)
            choice = output.choices[0]
            if choice.finish_reason != "stop":
                raise ValueError("回答未正常完成，不能接受截断输出")
            raw = choice.message.content or ""
            parsed = parse_response(raw, item)
            usage = output.usage.model_dump() if output.usage else None
            record = {"cache_key": item["cache_key"], "raw_content": raw, "finish_reason": choice.finish_reason,
                      "usage": usage, **{k: parsed[k] for k in ("response", "model_answer")}}
            write_json(self.cache / (item["cache_key"] + ".json"), record)
            row.update(status="complete", usage=usage, seconds=time.perf_counter() - started)
            write_json(self.ledger_path, self.ledger)
            return record
        except Exception as exc:
            row.update(status="failed", error_type=type(exc).__name__, http_status=getattr(exc, "status_code", None),
                       seconds=time.perf_counter() - started)
            write_json(self.ledger_path, self.ledger)
            raise RuntimeError(f"回答请求失败：{type(exc).__name__}；已停止且未重试") from None

    def answers(self):
        by_key, missing = {}, []
        for item in self.rows:
            key = item["cache_key"]
            if key in by_key:
                continue
            record = self.read_cache(item)
            if record is None and self.approved and (self.limit is None or self.new_requests < self.limit):
                record = self.request(item)
            if record is None:
                missing.append(key)
            else:
                by_key[key] = record
        return {"manifest_sha256": self.manifest_sha256, "complete": not missing,
                "cached_unique": len(by_key), "missing_unique": len(set(missing)),
                "new_requests": self.new_requests,
                # 完整payload相同时只复用原始回答，每个逻辑来源仍独立派生坐标。
                "rows": [{"id": row["id"], "config": row["config"], "cache_key": row["cache_key"],
                          **by_key[row["cache_key"]],
                          **parse_response(by_key[row["cache_key"]]["raw_content"], row)}
                         for row in self.rows if row["cache_key"] in by_key]}

    def complete_answers(self):
        self.approved = False
        result = self.answers()
        if not result["complete"] or len(result["rows"]) != len(self.rows):
            raise RuntimeError("全部四组回答缓存尚未完整，不能评分或导出盲审")
        return result

    def score(self):
        result = self.complete_answers()
        gold = {q["id"]: q for q in self.gold}
        scored = []
        for row in result["rows"]:
            refs = gold[row["id"]].get("gold_answers") or [gold[row["id"]]["gold_answer"]]
            scored.append({"id": row["id"], "config": row["config"],
                           "qa_f1": max(qa_f1_zh_score(row["response"]["answer"], ref) for ref in refs),
                           "raw_model_qa_f1": max(qa_f1_zh_score(row["model_answer"], ref) for ref in refs),
                           "is_blocked": row["response"]["is_blocked"],
                           "source_locations_valid": row["source_locations_valid"]})
        groups = {config: [r for r in scored if r["config"] == config] for config in CONFIGS}
        report = {"manifest_sha256": self.manifest_sha256, "primary": None,
                  "primary_status": "等待独立盲审core_correct_and_supported；自动F1不能替代", "rows": scored,
                  "secondary": {c: {"n": len(rs), "qa_f1_percent": round(statistics.mean(r["qa_f1"] for r in rs) * 100, 5),
                                    "raw_model_qa_f1_percent": round(statistics.mean(r["raw_model_qa_f1"] for r in rs) * 100, 5),
                                    "blocked_count": sum(r["is_blocked"] for r in rs)} for c, rs in groups.items()},
                  "qa_f1_target": "最终交付response.answer", "raw_model_qa_f1_target": "grounding前model_answer，仅诊断"}
        write_json(self.out / "automatic_scores.json", report)
        return report

    def export(self):
        result = self.complete_answers()
        inputs = {(r["config"], r["id"]): r for r in self.rows}
        gold = {q["id"]: q for q in self.gold}
        key, items = {}, []
        for row in sorted(result["rows"], key=lambda r: digest(["blind-review", r["id"], r["config"]])):
            blind_id = f"blind-{len(items)+1:04d}"
            source = inputs[(row["config"], row["id"])]
            key[blind_id] = {"id": row["id"], "config": row["config"], "cache_key": row["cache_key"]}
            items.append({"blind_id": blind_id, "question": source["question"],
                          "reference_answers": gold[row["id"]].get("gold_answers") or [gold[row["id"]]["gold_answer"]],
                          "reference_evidence": gold[row["id"]]["gold_evidence"],
                          "context_text": source["context_text"],
                          "segments": [{k: s[k] for k in ("char_start", "char_end", "text")} for s in source["segments"]],
                          "response": row["response"], "model_answer": row["model_answer"],
                          "review": {"core_correct": None, "core_supported": None, "all_claims_supported": None,
                                     "quote_supports_answer": None, "source_locations_valid": None,
                                     "appropriate_abstention": None, "notes": []}})
        write_json(self.out / "blind_key.json", key)
        write_json(self.out / "blind_review.json", {"manifest_sha256": self.manifest_sha256,
                                                    "primary": "core_correct_and_supported", "items": items})
        (self.out / "blind_rubric.md").write_text(
            "核心正确：回答准确、完整覆盖官方问题所问事实，参考答案用于辅助而非逐字匹配。\n"
            "核心有据：核心事实由提供的原文支持；引用文字存在不自动代表支持该事实。\n"
            "主指标只审核最终交付response.answer；model_answer用于识别guard过严，不代表交付准确率。\n"
            "正答没有引用不能记为来源有效；阻断或拒答可记来源不适用通过。引用不能跨不连续原文片段。\n"
            "本轮保留原应用guard；它可能接受跨断片拼接引用，独立原文坐标审计仍必须判来源无效。\n"
            "全部断言支持、引用支持答案、来源坐标正确、适当拒答分别独立评分。\n"
            "主指标core_correct_and_supported=core_correct且core_supported，未盲审前不得生成主指标。\n"
            "同题完全相同输入和交付的核心判定须一致；盲审员不读取映射，汇总守卫负责发现冲突并要求复核。\n"
            "方案和映射保存在独立blind_key.json，盲审员不要读取该文件。\n", encoding="utf-8")
        return {"exported": len(items), "primary_scored": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("run", "score", "export"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--approved-manifest-sha256")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 0:
        parser.error("--limit必须非负")
    run = AnswerRun(args.out, args.approved_manifest_sha256, args.limit)
    result = run.answers() if args.phase == "run" else getattr(run, args.phase)()
    if args.phase == "run":
        if run.approved:
            write_json(run.out / "answers.json", result)
        result = {key: value for key, value in result.items() if key != "rows"}
    print(json.dumps(result if args.phase != "score" else result["secondary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
