"""用Antigravity执行独立的4题三预算回答试验；失败即停。"""
import argparse
import copy
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from eval.runners.calibrate_antigravity_scoring import FIELDS, MODEL, RUBRIC, checked_response
from eval.runners.run_public_story_answers import grounding_modules, parse_response, qa_f1_zh_score

OUT = ROOT / "eval/experiments/public_story_antigravity_pilot"
CONFIGS = ("baseline8k", "candidate12k", "candidate16k")
CLI = [r"C:\Users\31437\AppData\Local\agy\bin\agy.exe", "--model", MODEL, "--effort", "high",
       "--mode", "plan", "--sandbox", "--disable-slash-commands", "--output-format", "stream-json", "--print-timeout", "180s"]


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8", newline="")
    temporary.replace(path)


def output_schema(kind):
    if kind == "answer":
        return grounding_modules()[0].ServiceResponse.model_json_schema()
    review = {"type": "object", "properties": {**{f: {"type": "boolean"} for f in FIELDS},
              "notes": {"type": "array", "items": {"type": "string"}, "minItems": 1}},
              "required": [*FIELDS, "notes"], "additionalProperties": False}
    item = {"type": "object", "properties": {"blind_id": {"type": "string"}, "review": review,
            "needs_review": {"type": "boolean"}}, "required": ["blind_id", "review", "needs_review"],
            "additionalProperties": False}
    return {"type": "object", "properties": {"items": {"type": "array", "items": item,
            "minItems": 1, "maxItems": 1}}, "required": ["items"], "additionalProperties": False}


def decode(stdout, answer=False, expected_model=MODEL, structured=False, expected_schema=None):
    normalized = copy.deepcopy([json.loads(line) for line in stdout.splitlines() if line.strip()])
    for event in normalized:
        if event.get("event") == "result":
            result = event["result"]
            if result.get("response", "").startswith("The prompt could not be submitted."):
                raise RuntimeError("Antigravity提供方拒绝提交输入：敏感词过滤，未取得模型结果")
            if result.get("denied_actions"):
                raise ValueError("工具动作被拒绝，任务未完成")
            result["response"] = re.sub(r"^```json\s*|\s*```$", "", result.get("response", "").strip())
    if structured:
        results = [e["result"] for e in normalized if e.get("event") == "result"]
        if len(results) != 1:
            raise ValueError("结构化结果数不符")
        result = results[0]
        schema = result.get("json_schema")
        if isinstance(schema, str):
            schema = json.loads(schema)
        if schema != (expected_schema or {"type": "object"}) or not isinstance(result.get("structured_output"), dict):
            raise ValueError("结构化结果或schema不符")
        # response是显示文本；指定schema时，以客户端的structured_output作为最终提交值。
        result["response"] = json.dumps(result["structured_output"], ensure_ascii=False)
        # CLI的finish是格式提交标记；只接受无任何操作工具字段的DONE标记。
        normalized = [e for e in normalized if not (e.get("event") == "step_update"
                      and e.get("step_update", {}).get("step_type") == "finish"
                      and e["step_update"].get("state") == "DONE"
                      and not e["step_update"].get("tool_name") and not e["step_update"].get("tool_info"))]
        # 部分CLI版本把格式提交的开始阶段记作tool/finish；它只提交结构化结果。
        normalized = [e for e in normalized if not (e.get("event") == "step_update"
                      and e.get("step_update", {}).get("step_type") == "tool"
                      and e["step_update"].get("tool_name") == "finish"
                      and e["step_update"].get("tool_info", {}).get("name") == "finish"
                      and e["step_update"].get("state") in {"ACTIVE", "DONE"})]
    payload, result = checked_response(normalized, expected_model)
    if answer and isinstance(payload, list):
        if len(payload) != 1 or not isinstance(payload[0], dict):
            raise ValueError("回答数组必须仅含一个答案对象")
        payload = payload[0]
    return payload, result


class Pilot:
    def __init__(self, rows, gold, out=OUT, limits=None, model=MODEL, cli=None):
        self.rows, self.gold, self.out = rows, gold, Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.scratch = self.out / "scratch"
        self.scratch.mkdir(exist_ok=True)
        self.ledger = json.loads((self.out / "attempts.json").read_text(encoding="utf-8")) if (self.out / "attempts.json").exists() else {}
        self.answers = []
        self.limits = limits or {"answer": 12, "score": 12}
        self.model, self.cli = model, CLI if cli is None else cli

    def request(self, prompt, kind):
        cli = self.cli.copy()
        schema = output_schema(kind) if "--json-schema" in cli else None
        if schema is not None:
            cli[cli.index("--json-schema")+1] = json.dumps(schema, ensure_ascii=False)
        key = hashlib.sha256(json.dumps([cli, prompt, kind], ensure_ascii=False).encode()).hexdigest()
        cache = self.out / "cache" / (key + ".json")
        if any(item["status"] != "complete" for item in self.ledger.values()):
            raise RuntimeError("已有失败或中断，停止且不自动重试")
        if cache.exists():
            record = json.loads(cache.read_text(encoding="utf-8"))
            if record["key"] != key or self.ledger.get(key, {}).get("status") != "complete":
                raise ValueError("缓存与账本不符")
            return decode(record["stdout"], answer=kind == "answer", expected_model=self.model,
                          structured=schema is not None, expected_schema=schema)
        if len(self.ledger) >= sum(self.limits.values()) or sum(item["kind"] == kind for item in self.ledger.values()) >= self.limits[kind]:
            raise RuntimeError("超过冻结答案或评分次数上限")
        # Windows按UTF-16计命令行长度；超限停止，不截断上下文。
        if len(subprocess.list2cmdline(cli + ["-p", prompt]).encode("utf-16-le")) // 2 > 30000:
            raise ValueError("显式提示超过命令行长度上限")
        self.ledger[key] = {"status": "pending", "kind": kind, "input_chars": len(prompt)}
        save(self.out / "attempts.json", self.ledger)
        try:
            output = subprocess.run(cli + ["-p", prompt], cwd=self.scratch, capture_output=True,
                                    text=True, encoding="utf-8", timeout=200)
            save(self.out / "events" / (key + ".json"), {"stdout": output.stdout, "stderr": output.stderr, "exit_code": output.returncode})
            if output.returncode:
                raise RuntimeError(f"Antigravity退出码{output.returncode}")
            payload, result = decode(output.stdout, answer=kind == "answer", expected_model=self.model,
                                     structured=schema is not None, expected_schema=schema)
            if kind == "answer":
                parse_response(json.dumps(payload, ensure_ascii=False), self.current_row)
            save(cache, {"key": key, "stdout": output.stdout})
            self.ledger[key].update(status="complete", usage=result.get("usage"))
            save(self.out / "attempts.json", self.ledger)
            return payload, result
        except Exception as error:
            self.ledger[key].update(status="failed", error=str(error))
            save(self.out / "attempts.json", self.ledger)
            raise

    def generate(self):
        for row in self.rows:
            self.generate_one(row)

    def generate_one(self, row):
        self.current_row = row
        payload, _ = self.request(answer_prompt(row), "answer")
        parsed = parse_response(json.dumps(payload, ensure_ascii=False), row)
        refs = self.gold[row["id"]].get("gold_answers") or [self.gold[row["id"]]["gold_answer"]]
        self.answers.append({"id": row["id"], "config": row["config"], **parsed,
                             "qa_f1": max(qa_f1_zh_score(parsed["response"]["answer"], ref) for ref in refs)})
        save(self.out / "answers.json", {"complete": len(self.answers) == len(self.rows), "rows": self.answers})
        print(f"answers {len(self.answers)}/{len(self.rows)}", flush=True)

    def score(self):
        if len(self.answers) != len(self.rows):
            raise RuntimeError("回答不完整，不能开始评分")
        by_key = {(row["id"], row["config"]): row for row in self.rows}
        for index, answer in enumerate(self.answers):
            self.score_one(answer, by_key[(answer["id"], answer["config"])], f"blind-{index:02d}")

    def score_one(self, answer, row, blind_id):
        ref = self.gold[answer["id"]]
        # 坐标由脚本校验，评分提示无需重复segments正文。
        item = {"blind_id": blind_id, "question": row["question"], "context_text": row["context_text"],
                "reference_answers": ref.get("gold_answers") or [ref["gold_answer"]],
                "response": answer["response"], "coordinate_audit": answer["source_locations_valid"]}
        prompt = RUBRIC + "\n本轮source_locations_valid直接复制coordinate_audit，这是本地坐标校验结论。\n" + json.dumps({"items": [item]}, ensure_ascii=False)
        payload, _ = self.request(prompt, "score")
        if set(payload) != {"items"} or len(payload["items"]) != 1:
            raise ValueError("评分项目数不符")
        score = payload["items"][0]
        review = score.get("review", {})
        if (score.get("blind_id") != blind_id or type(score.get("needs_review")) is not bool
                or set(review) != set(FIELDS) | {"notes"} or any(type(review[field]) is not bool for field in FIELDS)
                or not isinstance(review["notes"], list) or not review["notes"] or any(not isinstance(n, str) for n in review["notes"])):
            raise ValueError("评分标签或身份不符")
        review["source_locations_valid"] = answer["source_locations_valid"]
        answer.update(review=review, needs_review=score["needs_review"],
                      primary=None if score["needs_review"] else review["core_correct"] and review["core_supported"])
        self.report()
        print(f"scores {sum('review' in a for a in self.answers)}/{len(self.rows)}", flush=True)

    def report(self, error=None):
        save(self.out / "results.json", {"complete": len(self.answers) == len(self.rows) and all("review" in a for a in self.answers), "error": error, "rows": self.answers})
        lines = ["# Antigravity真实回答小试验", "", f"已生成{len(self.answers)}个回答，已评分{sum('review' in a for a in self.answers)}个。",
                 "4题三预算12个回答；同模型生成和评分，不能视为人工金标准或991题准确率。CLI无输出token硬上限。", "",
                 "|题号|方案|交付F1|核心正确且有据|引用坐标有效|待复核|", "|---|---|---:|---|---|---|"]
        lines += [f"|{a['id']}|{a['config']}|{a['qa_f1']:.3f}|{a.get('primary', '未评分')}|{a['source_locations_valid']}|{a.get('needs_review', '未评分')}|" for a in self.answers]
        if error:
            lines += ["", "停止原因：" + error]
        (self.out / "report.md").write_text("\n".join(lines), encoding="utf-8")


def answer_prompt(row):
    return "禁止工具、文件、命令和网络操作。只完成以下原system/user问答并返回指定JSON：\n" + json.dumps(row["messages"], ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    source = ROOT / "eval/experiments/public_story_answers"
    rows = json.loads((source / "inputs.json").read_text(encoding="utf-8"))["rows"]
    ids = []
    for bucket, count in (("small", 1), ("medium", 1), ("large", 2)):
        ids += sorted({r["id"] for r in rows if r["length_bucket"] == bucket})[:count]
    selected = [r for qid in ids for config in CONFIGS for r in rows if r["id"] == qid and r["config"] == config]
    if len(ids) != 4 or len(selected) != 12:
        raise ValueError("必须选齐4题12个输入")
    gold = {q["id"]: q for q in json.loads((source / "gold.json").read_text(encoding="utf-8"))["questions"]}
    pilot = Pilot(selected, gold)
    save(OUT / "inputs.json", {"rows": selected})
    prompts = [answer_prompt(r) for r in selected]
    manifest = {"model": MODEL, "cli": CLI, "questions": ids, "logical_answers": 12, "max_score_calls": 12,
                "answer_explicit_chars": sum(map(len, prompts)), "score_explicit_chars_cap": 360000,
                "output_tokens_hard_cap": None, "gold_enters_answer": False,
                "prompt_hashes": [hashlib.sha256(p.encode()).hexdigest() for p in prompts]}
    if (OUT / "manifest.json").exists() and json.loads((OUT / "manifest.json").read_text(encoding="utf-8")) != manifest:
        raise ValueError("冻结清单发生变化")
    save(OUT / "manifest.json", manifest)
    if args.prepare_only:
        print(json.dumps(manifest, ensure_ascii=False))
        return
    try:
        pilot.generate()
        pilot.score()
    except Exception as error:
        pilot.report(str(error))
        raise
    pilot.report()


if __name__ == "__main__":
    main()
