"""StoryRAG 端到端问答评测器。

跑一遍 eval/questions/*.json，对每个语料、每种题型给出：
- 检索侧：Recall@K（gold chunk 是否进入 top-k）、MRR
- 生成侧：LLM-as-judge 判 correct / partial / wrong
- 成本侧：prompt / completion token、端到端延迟

支持两种答题模式，用于做「RAG vs 全文塞上下文」的对照实验：
- ``rag``      ：走 StoryRAG 的完整链路（查询理解 → 多路召回 → 重排 → 生成 → 引用校验）
- ``fulltext`` ：把该语料正文按原文顺序拼成一大段，直接塞进模型上下文（超出预算则截断）

用法::

    python scripts/run_eval.py --probe
    python scripts/run_eval.py --mode rag --limit 5
    python scripts/run_eval.py --mode rag                      # 全量
    python scripts/run_eval.py --mode both --corpus 哈利波特     # 对照实验
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS_DIR = ROOT / "eval" / "questions"
RESULTS_DIR = ROOT / "eval" / "results"
ENV_LOCAL = ROOT / "eval" / ".env.local"

#: 系统兜底话术：出现这些说明这次调用根本没拿到模型输出，不能当"答错"计入准确率。
FALLBACK_MARKERS = ("内部服务响应异常", "请稍后再试")


def is_api_failure(text: str) -> bool:
    """答案为空或命中兜底话术 → 判定为 API 失败，与"答错"区分开。"""
    stripped = (text or "").strip()
    return (not stripped) or any(marker in stripped for marker in FALLBACK_MARKERS)


JUDGE_PROMPT = """你是小说问答评测的裁判。请判断【模型答案】与【标准答案】在事实层面是否一致。

规则：
- correct：核心事实全部正确（措辞不同、细节更丰富都算对）
- partial：答到了方向，但关键实体 / 数字 / 地点 / 关系错了或缺失
- wrong：答非所问、编造、或明确与标准答案矛盾
- 模型答案回答"原文未提及"而标准答案有内容 → wrong

只输出一个 JSON 对象，不要任何其它文字：
{{"verdict": "correct|partial|wrong", "reason": "一句话理由"}}

【问题】{question}
【标准答案】{gold}
【模型答案】{predicted}
"""


# --------------------------------------------------------------------------- #
# 环境与客户端
# --------------------------------------------------------------------------- #
def load_env() -> None:
    """先加载根 .env，再用 eval/.env.local 覆盖（评测专用凭据优先）。"""
    from env_loader import load_project_env

    load_project_env()
    if ENV_LOCAL.exists():
        for line in ENV_LOCAL.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            os.environ[key.strip()] = value.strip()


class MeteredClient:
    """包一层真实 client：累计 token 与调用耗时，但不改变任何调用行为。

    ``usage_missing`` 记录「响应里没有 usage 字段」的调用次数——网关偶发不返回
    usage 时，token 会被静默少算，汇总时必须能看出来，所以显式计数。
    """

    def __init__(self, inner):
        self._inner = inner
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.calls = 0
        self.usage_missing = 0
        self.latencies: list[float] = []

    def reset(self) -> None:
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.calls = 0
        self.usage_missing = 0
        self.latencies = []

    @property
    def chat(self):
        inner_chat = self._inner.chat

        class _Completions:
            def __init__(self, outer):
                self._outer = outer

            def create(self, *args, **kwargs):
                started = time.perf_counter()
                response = inner_chat.completions.create(*args, **kwargs)
                self._outer.latencies.append(time.perf_counter() - started)
                self._outer.calls += 1
                usage = getattr(response, "usage", None)
                if usage is None:
                    self._outer.usage_missing += 1
                else:
                    self._outer.prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
                    self._outer.completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)
                return response

        class _Chat:
            def __init__(self, outer):
                self.completions = _Completions(outer)

        return _Chat(self)

    def snapshot(self) -> dict:
        return {
            "calls": self.calls,
            "usage_missing": self.usage_missing,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "latency_sum_s": round(sum(self.latencies), 2),
        }


# --------------------------------------------------------------------------- #
# 语料全文（fulltext 基线用）
# --------------------------------------------------------------------------- #
def load_corpus_text(corpus: str, char_budget: int) -> tuple[str, int, int]:
    """按 (volume_index, chapter_index, chunk_index) 顺序拼出语料正文。

    返回 (截断后的正文, 原文总字符数, 是否发生截断)。
    """
    import chromadb
    from core.config import CHROMA_DB_DIR

    client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
    try:
        col = client.get_collection("langchain")
        got = col.get(where={"corpus_name": corpus})
    finally:
        pass

    docs = got.get("documents") or []
    metas = got.get("metadatas") or []

    def sort_key(meta: dict):
        def num(key: str) -> int:
            try:
                return int(meta.get(key, 0))
            except (TypeError, ValueError):
                return 0

        return (num("volume_index"), num("chapter_index"), num("chunk_index"))

    pairs = sorted(zip(metas, docs), key=lambda p: sort_key(p[0]))
    text = "\n".join(d for _, d in pairs)
    truncated = len(text) > char_budget
    return text[:char_budget], len(text), truncated


# --------------------------------------------------------------------------- #
# 两种答题模式
# --------------------------------------------------------------------------- #
def answer_rag(client, vector_db, question: str, corpus: str, top_k: int):
    from qa.service import answer_with_evidence

    result = answer_with_evidence(
        client=client,
        vector_db=vector_db,
        question=question,
        corpus_names=[corpus],
        top_k=top_k,
    )
    if isinstance(result, tuple) and len(result) == 2:
        retrieval_result, answer_obj = result
    else:
        retrieval_result, answer_obj = None, result

    chunk_ids: list[str] = []
    if retrieval_result is not None:
        for ranked in getattr(retrieval_result, "chunks", []) or []:
            meta = getattr(ranked.document, "metadata", {}) or {}
            cid = meta.get("chunk_id") or meta.get("id") or ""
            if cid:
                chunk_ids.append(str(cid))

    text = ""
    for attr in ("answer", "raw_answer", "text"):
        value = getattr(answer_obj, attr, None)
        if value:
            text = str(value)
            break
    if not text and isinstance(answer_obj, dict):
        text = str(answer_obj.get("answer") or answer_obj.get("raw_answer") or "")

    return text.strip(), chunk_ids


def answer_fulltext(client, corpus_text: str, question: str, corpus: str, model: str) -> str:
    prompt = (
        f"下面是小说《{corpus}》的原文（可能因长度限制被截断）。\n"
        "请只依据这段原文回答问题，不要使用你自己的外部知识；"
        "如果原文里找不到答案，就明确回答“原文未提及”。\n\n"
        f"<原文>\n{corpus_text}\n</原文>\n\n"
        f"问题：{question}\n"
        "请用一到三句话直接回答。"
    )
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
    )
    return (response.choices[0].message.content or "").strip()


def judge(client, question: str, gold: str, predicted: str, model: str) -> tuple[str, str]:
    # API 失败不是模型能力问题，单独归类，避免污染准确率
    if is_api_failure(predicted):
        return "error", "本次调用未拿到模型输出（API 失败），不计入准确率"
    prompt = JUDGE_PROMPT.format(question=question, gold=gold, predicted=predicted[:1500])
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        raw = (response.choices[0].message.content or "").strip()
        start, end = raw.find("{"), raw.rfind("}")
        if start >= 0 and end > start:
            data = json.loads(raw[start : end + 1])
            verdict = str(data.get("verdict", "")).strip().lower()
            if verdict in {"correct", "partial", "wrong"}:
                return verdict, str(data.get("reason", ""))[:200]
        return "error", f"judge 输出无法解析：{raw[:80]}"
    except Exception as exc:  # noqa: BLE001 - 评测要继续跑，不能因单题崩掉
        return "error", f"judge 失败：{type(exc).__name__}"


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["rag", "fulltext", "both", "retrieval"], default="rag")
    parser.add_argument("--corpus", action="append", default=None, help="只跑指定语料，可重复")
    parser.add_argument("--limit", type=int, default=0, help="每个语料最多跑几题（0 = 全部）")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--fulltext-chars", type=int, default=120_000, help="全文基线的字符预算")
    parser.add_argument("--fulltext-limit", type=int, default=0, help="全文基线每题语料上限")
    parser.add_argument("--sleep", type=float, default=2.0, help="每题之间的间隔秒数，规避限流")
    parser.add_argument("--out-dir", default=None,
                        help="固定输出目录；若该目录已有结果则自动续跑（跳过已完成且非失败的题）")
    parser.add_argument("--probe", action="store_true", help="只验证 API 与检索链路可用")
    args = parser.parse_args()

    load_env()

    from llm.client import create_deepseek_client, deepseek_model
    from retrieval.vectorstore import load_vector_db

    model = deepseek_model()
    # retrieval 模式只跑检索链路，不需要 chat 凭据（embedding 走 SiliconFlow）
    client = None if args.mode == "retrieval" else MeteredClient(create_deepseek_client())

    if args.probe:
        print(f"model = {model}")
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "只回复两个字：可用"}],
            temperature=0,
        )
        print("API 返回:", (response.choices[0].message.content or "").strip())
        print("usage:", client.snapshot())
        db = load_vector_db()
        print("向量库:", type(db).__name__)
        return 0

    vector_db = load_vector_db()
    files = sorted(QUESTIONS_DIR.glob("*.json"))
    if args.corpus:
        files = [f for f in files if f.stem in set(args.corpus)]

    modes = ["rag", "fulltext"] if args.mode == "both" else [args.mode]
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else RESULTS_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    all_records: dict[str, list[dict]] = {}
    corpus_text_cache: dict[str, tuple[str, int, bool]] = {}

    def flush(corpus: str, mode: str, records: list[dict]) -> None:
        """每题落盘：进程被中断也能续跑，不用从头再来。"""
        (out_dir / f"{corpus}-{mode}.json").write_text(
            json.dumps({"corpus": corpus, "mode": mode, "model": model, "records": records},
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        corpus = data.get("corpus") or path.stem
        questions = data["questions"]
        if args.limit:
            questions = questions[: args.limit]

        for mode in modes:
            if mode == "fulltext" and args.fulltext_limit:
                subset = questions[: args.fulltext_limit]
            else:
                subset = questions

            # 续跑：读回已有结果，已完成的题不再重跑（失败题会重跑）
            existing_path = out_dir / f"{corpus}-{mode}.json"
            records: list[dict] = []
            if existing_path.exists():
                try:
                    records = json.loads(existing_path.read_text(encoding="utf-8")).get("records", [])
                except json.JSONDecodeError:
                    records = []
            done_ids = {r["id"] for r in records if r.get("verdict") != "error"}
            pending = [q for q in subset if q["id"] not in done_ids]

            if mode == "fulltext" and corpus not in corpus_text_cache:
                text, total, truncated = load_corpus_text(corpus, args.fulltext_chars)
                corpus_text_cache[corpus] = (text, total, truncated)
                print(f"[全文] {corpus}: 原文 {total} 字符，预算 {args.fulltext_chars}，截断={truncated}")

            print(f"\n=== {corpus} / {mode} / 共 {len(subset)} 题，待跑 {len(pending)} 题 ===")
            for idx, q in enumerate(pending, 1):
                if client is not None:
                    client.reset()
                started = time.perf_counter()
                predicted = ""
                try:
                    if mode == "rag":
                        predicted, chunk_ids = answer_rag(client, vector_db, q["question"], corpus, args.top_k)
                    elif mode == "retrieval":
                        from retrieval.ranking import retrieve_context

                        result = retrieve_context(
                            vector_db,
                            q["question"],
                            corpus_names=[corpus],
                            top_k=args.top_k,
                            use_llm_enrichment=False,
                        )
                        chunk_ids = [
                            str((getattr(r.document, "metadata", {}) or {}).get("chunk_id") or "")
                            for r in getattr(result, "chunks", []) or []
                        ]
                        chunk_ids = [c for c in chunk_ids if c]
                    else:
                        corpus_text = corpus_text_cache[corpus][0]
                        predicted = answer_fulltext(client, corpus_text, q["question"], corpus, model)
                        chunk_ids = []
                except Exception as exc:  # noqa: BLE001
                    predicted, chunk_ids = "", []
                    print(f"  [{idx}] 失败 {type(exc).__name__}: {exc}")

                # API 瞬时限流会产出兜底话术，重跑一次再判定，避免把故障算成模型答错
                if mode != "retrieval" and is_api_failure(predicted):
                    print(f"  [{idx}] API 失败，{args.sleep:.0f}s 后重试")
                    time.sleep(args.sleep)
                    try:
                        if mode == "rag":
                            predicted, chunk_ids = answer_rag(client, vector_db, q["question"], corpus, args.top_k)
                        else:
                            corpus_text = corpus_text_cache[corpus][0]
                            predicted = answer_fulltext(client, corpus_text, q["question"], corpus, model)
                    except Exception as exc:  # noqa: BLE001
                        predicted = ""

                elapsed = time.perf_counter() - started

                # gold 可能是一块，也可能是一组（外部数据集里 gold 证据常跨块）。
                # 命中定义：top-k 里出现了**任意一块** gold 块，取最早出现的排名。
                gold = q.get("gold_chunk_ids") or q["gold_chunk_id"]
                gold_ids = [gold] if isinstance(gold, str) else list(gold)
                gold_set = {g for g in gold_ids if g}
                hit_rank = 0
                for rank, cid in enumerate(chunk_ids, start=1):
                    if cid in gold_set:
                        hit_rank = rank
                        break
                if mode == "retrieval":
                    verdict, reason, usage = "n/a", "", {"calls": 0, "usage_missing": 0,
                                                         "prompt_tokens": 0,
                                                         "completion_tokens": 0, "latency_sum_s": 0.0}
                else:
                    verdict, reason = judge(client, q["question"], q["gold_answer"], predicted, model)
                    usage = client.snapshot()

                records.append(
                    {
                        "id": q["id"],
                        "question_type": q["question_type"],
                        "question": q["question"],
                        "gold_answer": q["gold_answer"],
                        "predicted": predicted,
                        "verdict": verdict,
                        "reason": reason,
                        "recall_hit": bool(hit_rank),
                        "hit_rank": hit_rank,
                        "rr": (1.0 / hit_rank) if hit_rank else 0.0,
                        "latency_s": round(elapsed, 2),
                        **usage,
                    }
                )
                flag = {"correct": "O", "partial": "~", "wrong": "X", "error": "E"}.get(verdict, "-")
                print(f"  [{idx}/{len(pending)}] {q['id']:<11} {flag} 召回={'Y' if hit_rank else 'N'} "
                      f"{elapsed:5.1f}s  tok={usage['prompt_tokens']}", flush=True)
                flush(corpus, mode, records)
                if mode != "retrieval":
                    time.sleep(args.sleep)

            all_records[f"{corpus}|{mode}"] = records
            flush(corpus, mode, records)

    missing = sum(
        r.get("usage_missing", 0) for recs in all_records.values() for r in recs
    )
    if missing:
        print(
            f"\n[警告] 有 {missing} 次调用的响应未返回 usage，这些题的 prompt token 被少算；"
            "汇总时请用中位数而非均值（见 scripts/eval_report.py）。\n"
        )

    report = build_report(all_records, model, args)
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"\n结果目录：{out_dir}")
    return 0


def _stats(records: list[dict]) -> dict:
    """准确率的分母剔除 API 失败题：故障不该算成模型答错。"""
    n = len(records)
    c = Counter(r["verdict"] for r in records)
    err = c.get("error", 0)
    valid = n - err
    return {
        "n": n,
        "correct": c.get("correct", 0),
        "partial": c.get("partial", 0),
        "wrong": c.get("wrong", 0),
        "error": err,
        "valid": valid,
        "acc": c.get("correct", 0) / valid * 100 if valid else 0.0,
        "wide": (c.get("correct", 0) + c.get("partial", 0)) / valid * 100 if valid else 0.0,
        "recall": sum(1 for r in records if r["recall_hit"]) / n * 100 if n else 0.0,
        "mrr": sum(r["rr"] for r in records) / n if n else 0.0,
        "lat": statistics.mean(r["latency_s"] for r in records) if n else 0.0,
        "pt": sum(r["prompt_tokens"] for r in records),
        # 网关偶发不返回 usage，会让个别题 token 记成 0；报「每题体量」时用中位数才不被拉偏。
        "pt_med": statistics.median(r["prompt_tokens"] for r in records) if n else 0.0,
        "usage_missing": sum(r.get("usage_missing", 0) for r in records),
        "ct": sum(r["completion_tokens"] for r in records),
    }


def build_report(all_records: dict[str, list[dict]], model: str, args) -> str:
    lines = [
        f"# StoryRAG 端到端评测报告",
        "",
        f"- 生成模型：`{model}`",
        f"- top_k：{args.top_k}（fulltext 模式不适用）",
        f"- 全文字符预算：{args.fulltext_chars}",
        "",
    ]

    # 全局（按模式聚合）
    by_mode: dict[str, list[dict]] = defaultdict(list)
    for key, records in all_records.items():
        by_mode[key.split("|")[1]].extend(records)

    lines.append("## 一、总体")
    lines.append("")
    lines.append("| 模式 | 题数 | 有效题 | correct | partial | wrong | API失败 | 准确率 | 宽准确率(≥partial) | Recall@K | MRR | 平均延迟 | prompt token/题(中位) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for mode, records in by_mode.items():
        if not records:
            continue
        s = _stats(records)
        lines.append(
            f"| {mode} | {s['n']} | {s['valid']} | {s['correct']} | {s['partial']} | {s['wrong']} | {s['error']} | "
            f"{s['acc']:.1f}% | {s['wide']:.1f}% | {s['recall']:.1f}% | {s['mrr']:.3f} | {s['lat']:.1f}s | {s['pt_med']:,.0f} |"
        )

    # 按题型
    rag_records = by_mode.get("rag") or by_mode.get("retrieval") or []
    mode_label = "rag" if by_mode.get("rag") else "检索"
    lines += ["", f"## 二、按题型（{mode_label} 模式）", ""]
    lines.append("| 题型 | 题数 | 有效题 | correct | partial | wrong | API失败 | 准确率 | Recall@K | MRR |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    if rag_records:
        by_type: dict[str, list[dict]] = defaultdict(list)
        for r in rag_records:
            by_type[r["question_type"]].append(r)
        for qtype in sorted(by_type):
            s = _stats(by_type[qtype])
            lines.append(
                f"| {qtype} | {s['n']} | {s['valid']} | {s['correct']} | {s['partial']} | {s['wrong']} | {s['error']} | "
                f"{s['acc']:.1f}% | {s['recall']:.1f}% | {s['mrr']:.3f} |"
            )

    # 按语料
    lines += ["", "## 三、按语料", ""]
    lines.append("| 语料 | 模式 | 题数 | 有效题 | correct | API失败 | 准确率 | Recall@K | MRR | 平均延迟 | prompt token/题(中位) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key in sorted(all_records):
        corpus, mode = key.split("|")
        rs = all_records[key]
        if not rs:
            continue
        s = _stats(rs)
        lines.append(
            f"| {corpus} | {mode} | {s['n']} | {s['valid']} | {s['correct']} | {s['error']} | {s['acc']:.1f}% | "
            f"{s['recall']:.1f}% | {s['mrr']:.3f} | {s['lat']:.1f}s | {s['pt_med']:,.0f} |"
        )

    # 错题清单
    wrong = [r for r in rag_records if r["verdict"] == "wrong"]
    if wrong:
        lines += ["", "## 四、RAG 模式错题清单", ""]
        lines.append("| 题号 | 题型 | 问题 | 标准答案 | 模型答案 | 召回 |")
        lines.append("|---|---|---|---|---|---|")
        for r in wrong[:40]:
            q = r["question"].replace("|", "/")[:40]
            g = r["gold_answer"].replace("|", "/")[:60]
            p = (r["predicted"] or "(空)").replace("|", "/")[:60]
            lines.append(f"| {r['id']} | {r['question_type']} | {q} | {g} | {p} | {'Y' if r['recall_hit'] else 'N'} |")

    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
