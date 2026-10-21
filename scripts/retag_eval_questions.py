"""按 eval/question_types.json 的分类体系，统一校验并重打 eval/questions/*.json 的题型。

为什么要单独一个脚本：题型是人工判定的结果，但判定结果必须**可复现、可审计**。
把「改判了哪些题」集中成一张 overrides 表，任何人跑一次脚本就能得到同样的分布，
而不是散落在一次次手动编辑里。

用法::

    python scripts/retag_eval_questions.py          # 应用改判 + 校验 + 打印分布
    python scripts/retag_eval_questions.py --check  # 只校验，不写盘
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS_DIR = ROOT / "eval" / "questions"
TYPES_PATH = ROOT / "eval" / "question_types.json"

#: 人工改判表：题目 id -> 新题型。
#: 只登记「与出题时初判不一致」的题，其余沿用文件里已有的 question_type。
#: 判定依据是「答案的核心是什么」，见 question_types.json 的 notes。
OVERRIDES: dict[str, str] = {
    # 答案核心是空间/场所 → location
    "hp-01": "location",          # 德思礼家住址（女贞路 4 号）
    "lotr-02": "location",        # 树沐河 / 迷雾山脉尾端 / 法贡森林
    "lotr-05": "location",        # 捻苦路纳（萨鲁曼之谷）
    "asoaif-04": "location",      # 旧镇学城
    "asoaif-09": "location",      # 闪光塔，西岸悬崖上
    "mk-19": "location",          # 饭田线本长筱车站
    # 答案核心是情绪 / 态度 / 内心渴望 → emotion
    "ag-08": "emotion",           # 劳拉「想重新活过来」的渴望
    "asoaif-19": "emotion",       # 梅里巴德对「九铜板王之战」的态度
    "mk-10": "emotion",           # 草介的偏好 + 八奈见的自我否定
}


def load_types() -> dict[str, dict]:
    data = json.loads(TYPES_PATH.read_text(encoding="utf-8"))
    return {t["key"]: t for t in data["types"]}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="只校验，不写盘")
    args = parser.parse_args()

    types = load_types()
    valid = set(types)
    problems: list[str] = []
    per_corpus: dict[str, Counter] = {}
    overall: Counter = Counter()
    retagged: list[str] = []

    for path in sorted(QUESTIONS_DIR.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        corpus = data.get("corpus") or path.stem
        counter: Counter = Counter()
        changed = False

        for q in data["questions"]:
            qid = q["id"]
            old = q.get("question_type", "")
            new = OVERRIDES.get(qid, old)
            if new != old:
                retagged.append(f"{qid}: {old} -> {new}")
                q["question_type"] = new
                changed = True
            if new not in valid:
                problems.append(f"{path.name} {qid}: 未知题型 {new!r}")
                continue
            counter[new] += 1
            overall[new] += 1

        per_corpus[corpus] = counter
        if changed and not args.check:
            path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

    total = sum(overall.values())
    print(f"题型体系：{len(types)} 类，共校验 {total} 道题\n")

    print("== 全局分布 ==")
    for key, t in types.items():
        n = overall.get(key, 0)
        bar = "█" * n
        print(f"  {key:<12} {t['name']:<8} {n:>3}  ({n / total * 100:4.1f}%)  {bar}")
    print(f"  {'合计':<12} {'':<8} {total:>3}")

    print("\n== 分语料分布 ==")
    header = "语料".ljust(24) + "".join(t["name"][:4].rjust(7) for t in types.values()) + "  合计"
    print(header)
    for corpus, counter in per_corpus.items():
        row = corpus.ljust(24) + "".join(str(counter.get(k, 0)).rjust(7) for k in types) + str(sum(counter.values())).rjust(7)
        print(row)

    if retagged:
        print(f"\n== 本次改判 {len(retagged)} 题 ==")
        for line in retagged:
            print(f"  {line}")

    if problems:
        print("\n[FAIL] 存在不合法题型：")
        for p in problems:
            print(f"  {p}")
        return 1

    missing = [k for k in types if overall.get(k, 0) == 0]
    if missing:
        print(f"\n[WARN] 以下题型没有任何题目：{missing}")
    print("\n[OK] 全部题型合法")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
