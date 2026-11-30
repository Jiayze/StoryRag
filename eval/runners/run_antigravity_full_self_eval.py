"""991题三预算全量生成与同模型自评；主agent不参与答案判分。"""
import argparse
import hashlib
import json
import shutil
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from eval.runners.run_antigravity_answer_pilot import CLI, CONFIGS, MODEL, Pilot, answer_prompt, output_schema, save

OUT = ROOT / "eval/experiments/public_story_antigravity_full"
SONNET = "claude-sonnet-4-6"


def model_settings(model):
    if model == MODEL:
        return OUT, CLI
    if model != SONNET:
        raise ValueError("本轮只支持已验证的Gemini和Sonnet")
    cli = CLI.copy()
    cli[cli.index("--model")+1] = model
    effort = cli.index("--effort")
    del cli[effort:effort+2]
    # 由客户端保证JSON对象封装，答案和自评均适用；旧实验原样保留。
    cli.extend(["--json-schema", '{"type":"object"}'])
    return ROOT / "eval/experiments/public_story_antigravity_full_sonnet_schema", cli


class FullRun(Pilot):
    def report(self, error=None):
        done = [a for a in self.answers if "review" in a]
        complete = len(done) == len(self.rows)
        groups = {}
        for config in CONFIGS:
            rows = [a for a in done if a["config"] == config]
            groups[config] = {"scored": len(rows), "correct_and_supported": sum(a["primary"] is True for a in rows),
                              "uncertain": sum(a["needs_review"] for a in rows),
                              "valid_source": sum(a["source_locations_valid"] for a in rows),
                              "qa_f1": statistics.mean(a["qa_f1"] for a in rows) if rows else None}
        result = {"complete": complete, "expected_questions": 991, "expected_answers": len(self.rows),
                  "generated": len(self.answers), "scored": len(done), "unique_questions_scored": len({a["id"] for a in done}),
                  "model": self.model, "scoring": "同模型自评，主agent未参与答案判分", "root_content_reviews": 0,
                  "error": error, "groups": groups, "rows": self.answers}
        save(self.out / "results.json", result)
        lines = ["# 991题Antigravity全量回答与自评", "", f"状态：{'完成' if complete else '进行中或中断'}。已生成{len(self.answers)}/{len(self.rows)}，已评分{len(done)}/{len(self.rows)}。",
                 f"固定{self.model}；答案生成无gold，另一次调用使用参考答案和原文自评。主agent内容复核0。", "",
                 "|预算|已评分/991|自评正确且有据|不确定|引用坐标有效|交付F1平均|", "|---|---:|---:|---:|---:|---:|"]
        for config, group in groups.items():
            f1 = f"{group['qa_f1']*100:.2f}%" if group["qa_f1"] is not None else "待完成"
            lines.append(f"|{config}|{group['scored']}|{group['correct_and_supported']}|{group['uncertain']}|{group['valid_source']}|{f1}|")
        lines += ["", "同模型自评不等同独立人工准确率。不确定判定保留，不由主agent改分。部分结果不能外推991题。CLI没有输出token硬上限。"]
        if error:
            lines += ["", "停止原因：" + error]
        (self.out / "report.md").write_text("\n".join(lines), encoding="utf-8")


def prepare(model=MODEL):
    out, cli = model_settings(model)
    base = ROOT / "eval/experiments/public_story_answers"
    rows = json.loads((base / "inputs.json").read_text(encoding="utf-8"))["rows"]
    rows = sorted([r for r in rows if r["config"] in CONFIGS], key=lambda r: (r["id"], CONFIGS.index(r["config"])))
    gold = {q["id"]: q for q in json.loads((base / "gold.json").read_text(encoding="utf-8"))["questions"]}
    if len(gold) != 991 or len(rows) != 2973 or any({r["id"] for r in rows if r["config"] == c} != set(gold) for c in CONFIGS):
        raise ValueError("三预算必须完整覆盖同一991题")
    unique = {hashlib.sha256(answer_prompt(r).encode()).hexdigest(): answer_prompt(r) for r in rows}
    manifest = {"model": model, "cli": cli, "questions": 991, "contexts": len({r["story_id"] for r in rows}),
                "configs": list(CONFIGS), "logical_answers": len(rows), "max_answer_calls": len(unique),
                "max_score_calls": len(rows), "answer_explicit_chars": sum(map(len, unique.values())),
                "score_explicit_chars_cap": len(rows)*30000, "gold_enters_answer": False,
                "root_content_reviews": 0, "output_tokens_hard_cap": None,
                "source_inputs_sha256": hashlib.sha256((base / "inputs.json").read_bytes()).hexdigest(),
                "source_gold_sha256": hashlib.sha256((base / "gold.json").read_bytes()).hexdigest(),
                "answer_prompt_hashes": sorted(unique), "failure_policy": "失败即停，不自动重试或更换模型"}
    if "--json-schema" in cli:
        manifest["structured_schemas"] = {kind: output_schema(kind) for kind in ("answer", "score")}
    if (out / "manifest.json").exists() and json.loads((out / "manifest.json").read_text(encoding="utf-8")) != manifest:
        raise ValueError("全量冻结清单变化")
    save(out / "manifest.json", manifest)
    run = FullRun(rows, gold, out, {"answer": len(unique), "score": len(rows)}, model=model, cli=cli)
    # 只复用小试验已成功的回答；其旧评分经过主agent抽查，不导入本轮自评。
    old_dir = ROOT / "eval/experiments/public_story_antigravity_pilot"
    if model == MODEL and not run.ledger and (old_dir / "attempts.json").exists():
        old = json.loads((old_dir / "attempts.json").read_text(encoding="utf-8"))
        for key, item in old.items():
            if item["kind"] == "answer" and item["status"] == "complete":
                (out / "cache").mkdir(exist_ok=True)
                shutil.copy2(old_dir / "cache" / (key+".json"), out / "cache" / (key+".json"))
                run.ledger[key] = {**item, "reused_from_pilot": True}
        save(out / "attempts.json", run.ledger)
    return run, manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--model", choices=(MODEL, SONNET), default=MODEL)
    args = parser.parse_args()
    run, manifest = prepare(args.model)
    if args.prepare_only:
        print(json.dumps({k:v for k,v in manifest.items() if k != "answer_prompt_hashes"}, ensure_ascii=False))
        return
    try:
        for row in run.rows:
            run.generate_one(row)
            answer = run.answers[-1]
            # 同题同载荷复用自评，盲编号不泄露预算或方案。
            identity = [row["question"], row["context_text"], answer["response"], answer["source_locations_valid"]]
            blind_id = "blind-" + hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode()).hexdigest()[:24]
            run.score_one(answer, row, blind_id)
    except Exception as error:
        run.report(str(error))
        raise
    run.report()


if __name__ == "__main__":
    main()
