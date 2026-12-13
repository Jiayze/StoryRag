"""按 corpus 粒度安全建库 + 建库前连通性探针（**绝不重建整库**）。

普通建库请使用 build_db.py。本脚本供单库评测使用，支持单独选择 provider、限量增量更新和连通性探针。
--probe 会向配置服务发送测试文本和所选语料的片段。--env-local 会以 eval/.env.local 覆盖根配置。
默认对选中的书完整建库，--limit 仅增量处理所选文件。写入中断后可用 build_db.py --recover 恢复。

用法::

    # 1) 探针：验证向量编码和富化通路
    python scripts/build_corpus_db.py --corpus CLongEval-LStQA --probe --env-local

    # 2) 全量建库
    python scripts/build_corpus_db.py --corpus CLongEval-LStQA --env-local

    # 只建前 3 个文件（小样验证，注意会把这 3 个文件的结果持久化到 processed/）
    python scripts/build_corpus_db.py --corpus CLongEval-LStQA --env-local --limit 3
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

ENV_LOCAL = ROOT / "eval" / ".env.local"


# --------------------------------------------------------------------------- #
# 环境装填（必须发生在任何项目模块 import 之前）
# --------------------------------------------------------------------------- #
def _read_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if key:
            values[key] = value.strip().strip('"').strip("'")
    return values


#: provider 预设：把「富化走谁」这件事写死成可选项，避免每次手改环境变量。
#: 注意 ``embedding`` 永远走根 .env 里的 SILICONFLOW_* —— 换 embedding 等于换向量空间，
#: 会和现有 5 部语料不兼容，所以这里**故意不提供**改 embedding 的入口。
PROVIDERS = {
    "env": {
        "desc": "只用根 .env（当前是 opencode 的 DEEPSEEK_API_BASE）",
        "host": None,
        "override": {},
    },
    "agentrouter": {
        "desc": "根 .env + eval/.env.local 硬覆盖（agentrouter.org + deepseek-v4-flash）",
        "host": "agentrouter.org",
        "env_local": True,
        "override": {},
    },
    "siliconflow": {
        "desc": "富化改走 SiliconFlow 的**免费**模型（embedding 本来就在 SiliconFlow）",
        "host": "api.siliconflow.cn",
        "override": {
            "DEEPSEEK_API_BASE": "https://api.siliconflow.cn/v1",
            # 用同一个 SiliconFlow key 做富化；embedding 也用它，所以只需一把 key
            "DEEPSEEK_API_KEY": "__SILICONFLOW_KEY__",
            # 实测：Qwen2.5-7B-Instruct 在 SiliconFlow 上是免费模型（账单 ¥0.0000），
            # 单次 ~3.0s，支持 response_format=json_object，且正常返回 usage。
            "DEEPSEEK_MODEL": "Qwen/Qwen2.5-7B-Instruct",
            "DEEPSEEK_REQUEST_TIMEOUT_SECONDS": "60",
            # 富化题面是"中文小说片段抽取关键词/人物/关系"，不需要多模态请求头
            "RAG_EXTRA_HEADERS_JSON": "",
        },
    },
}


def load_env(*, provider: str) -> dict[str, str]:
    """根 .env 打底（不覆盖已有环境变量），再按 provider 预设硬覆盖。"""
    applied: dict[str, str] = {}
    for key, value in _read_env_file(ROOT / ".env").items():
        os.environ.setdefault(key, value)
        applied.setdefault(key, value)

    preset = PROVIDERS[provider]

    # env_loader 用的是 setdefault —— 已存在的键它不会改。所以"让某个预设生效"
    # 必须自己硬写 os.environ，不能只靠 load_project_env()。
    if preset.get("env_local"):
        for key, value in _read_env_file(ENV_LOCAL).items():
            os.environ[key] = value
            applied[key] = value

    for key, value in preset["override"].items():
        if value == "__SILICONFLOW_KEY__":
            value = (os.getenv("SILICONFLOW_API_KEY") or "").strip()
        os.environ[key] = value
        applied[key] = value
    return applied


def _mask(secret: str) -> str:
    return "<已设置>" if (secret or "").strip() else "<未设置>"


def _host(url: str) -> str:
    try:
        parsed = urlsplit(url)
        return (parsed.hostname or "") if parsed.scheme in {"http", "https"} else ""
    except ValueError:
        return ""


def print_diagnostics(*, expect_host: str | None) -> bool:
    """打印当前生效的 provider 配置；返回是否通过 host 校验。"""
    api_base = (os.getenv("DEEPSEEK_API_BASE") or "").strip()
    host = _host(api_base)
    model = (os.getenv("DEEPSEEK_MODEL") or "").strip()
    preprocess_model = (os.getenv("RAG_PREPROCESS_DEEPSEEK_MODEL") or "").strip()

    print("=" * 72)
    print("本次建库生效的配置")
    print("=" * 72)
    print(f"  DEEPSEEK_API_BASE host : {host or '<未设置或地址无效>'}")
    print(f"  DEEPSEEK_MODEL         : {model or '<未设置,回退 deepseek-v4-pro>'}")
    print(f"  富化实际用的模型        : {preprocess_model or model or 'deepseek-v4-pro'}")
    print(f"  DEEPSEEK_API_KEY       : {_mask(os.getenv('DEEPSEEK_API_KEY') or '')}")
    print(f"  SILICONFLOW_API_BASE   : {_host(os.getenv('SILICONFLOW_API_BASE') or '') or '<未设置或地址无效>'}")
    print(f"  SILICONFLOW_API_KEY    : {_mask(os.getenv('SILICONFLOW_API_KEY') or '')}")
    print(f"  RAG_EXTRA_HEADERS_JSON : {_mask(os.getenv('RAG_EXTRA_HEADERS_JSON') or '')}")
    print(f"  chunk / overlap        : {os.getenv('RAG_PREPROCESS_CHUNK_SIZE') or '800'}"
          f" / {os.getenv('RAG_PREPROCESS_CHUNK_OVERLAP') or '120'}")
    print(f"  富化并发                : {os.getenv('RAG_PREPROCESS_CONCURRENCY') or '32'}")
    print(f"  RAG_PREPROCESS_USE_DEEPSEEK : {os.getenv('RAG_PREPROCESS_USE_DEEPSEEK', 'true')}")
    print(f"  RAG_PREPROCESS_ALLOW_FALLBACK : {os.getenv('RAG_PREPROCESS_ALLOW_FALLBACK', 'false')}")
    print()
    print("  探针和建库可能产生费用。请以当前模型服务商的账单和计价为准。")

    if expect_host and expect_host != "none":
        ok = host == expect_host or host.endswith(f".{expect_host}")
        print(
            f"[provider 校验] 期望 host 含 '{expect_host}' → "
            f"{'通过 ✅' if ok else '不通过 ❌'}"
        )
        if not ok:
            print("  说明：当前 base_url 不是期望的 provider。"
                  "若要切到 agentrouter，请确认 eval/.env.local 里 "
                  "DEEPSEEK_API_BASE=https://agentrouter.org/v1 并带 --env-local。")
        print()
        return ok
    return True


# --------------------------------------------------------------------------- #
# 探针
# --------------------------------------------------------------------------- #
def check_embedding() -> bool:
    """单独验证 embedding 通路——建库的另一半，且它比富化更致命。

    embedding 挂了就一个块都写不进库，跟富化用哪个 LLM 完全无关；
    而且查询侧也走同一路，所以它挂了连评测都跑不了。
    """
    from openai import OpenAI

    from retrieval.config import embedding_api_base, embedding_api_key, embedding_model

    base = embedding_api_base()
    model = embedding_model()
    key = embedding_api_key()
    print(f"[embedding 探针] {_host(base)}  model={model}  key={_mask(key)}")
    if not key:
        print("  ❌ SILICONFLOW_API_KEY 为空")
        return False
    client = OpenAI(api_key=key, base_url=base, timeout=60, max_retries=0)
    started = time.monotonic()
    try:
        response = client.embeddings.create(model=model, input=["金斗坪村开渠工程动工那天。"])
    except Exception as exc:  # noqa: BLE001
        print(f"  ❌ {time.monotonic() - started:.1f}s  {type(exc).__name__}")
        return False
    vector = response.data[0].embedding
    print(f"  ✅ {time.monotonic() - started:.1f}s  维度={len(vector)}  usage={getattr(response, 'usage', None)}")
    return True


def run_probe(corpus: str, sample_index: int) -> int:
    """各发 1 次请求验证「embedding + LLM 富化」两条链路；不碰向量库。"""
    from core.config import CHROMA_DB_DIR  # noqa: F401 — 只做一次 import 检查
    from llm.client import deepseek_api_base, deepseek_model
    from preprocessing.enrichment import build_enricher

    # 先验 embedding：它是建库的硬前提，挂了就没必要再看富化。
    print("---- 第一半：embedding（每块都要用，挂了就一个块都写不进去）----")
    if not check_embedding():
        print("\nembedding 不通 → 建库无法进行。SiliconFlow 余额为负时连免费模型也会 402，"
              "先确认余额为正。")
        return 1
    print("\n---- 第二半：LLM 富化 ----")

    corpus_dir = ROOT / "docs" / corpus
    files = sorted(corpus_dir.glob("*.txt"))
    if not files:
        print(f"找不到语料文件：{corpus_dir}")
        return 2

    target = files[min(sample_index, len(files) - 1)]
    text = target.read_text(encoding="utf-8")
    # 取中段 600 字符：开头常是标题/铺垫，中段更能代表真实富化难度
    mid = max(0, len(text) // 2 - 300)
    sample = text[mid: mid + 600]

    enricher = build_enricher(enabled=True)
    assert enricher is not None
    print(f"[探针] 语料 {corpus}，样本 {target.name}（共 {len(files)} 个文件）")
    print(f"[探针] host={_host(deepseek_api_base())} model={enricher.model}"
          f"（DEEPSEEK_MODEL={deepseek_model()}）")
    print(f"[探针] 送入 {len(sample)} 字符…")

    started = time.monotonic()
    try:
        result = enricher.enrich_chunk(
            chapter_title="探针样本",
            text=sample,
            fallback_keywords=[],
            fallback_metadata={},
        )
    except Exception as exc:  # noqa: BLE001 — 探针的职责就是把错误原样摊给用户看
        elapsed = time.monotonic() - started
        print(f"\n❌ 探针失败（{elapsed:.1f}s）：{type(exc).__name__}")
        print("   排查顺序：key 是否有效 → base_url 是否可达 → 模型 id 是否存在"
              " → 是否支持 response_format=json_object。")
        return 1

    elapsed = time.monotonic() - started
    print(f"\n✅ 探针成功（{elapsed:.1f}s）")
    print(f"   used_llm      : {result.used_llm}")
    print(f"   degraded      : {result.degraded}")
    print(f"   summary       : {result.summary[:80]}{'…' if len(result.summary) > 80 else ''}")
    print(f"   keywords      : {result.keywords[:8]}")
    print(f"   relations     : {result.relations[:3]}")
    print(f"   metadata keys : {list(result.metadata)}")
    print(f"   请求计数/缓存命中: {enricher._request_count} / {enricher._cache_hit_count}")

    if not result.used_llm:
        print("\n⚠️ used_llm=False —— 请求没拿到可用的 JSON，等于白建库。"
              "建库前请先解决这个。")
        return 1
    if not result.keywords and not result.relations and not result.metadata:
        print("\n⚠️ 富化结果为空（关键词/关系/元数据全空），检索侧基本拿不到增益。")
    return 0


# --------------------------------------------------------------------------- #
# 并发探针：试出 provider 能吃多少并发
# --------------------------------------------------------------------------- #
def run_concurrency_probe(corpus: str, *, concurrency: int, requests: int) -> int:
    """并发发 N 次富化请求，看成功率与延迟——用来给 --concurrency 定值。

    建库的成本结构是：每个故事的「章富化 → 块富化 → 角色索引」三步**串行**，
    只有块富化那一步能吃并发。所以并发定低了整场就是几十×线程数的墙钟时间，
    定高了撞 429（而重试只有 3 次、退避 1s/2s，很容易直接判死整次建库）。
    先花几十次调用量出安全水位，比事后重跑整库便宜。
    """
    import statistics
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from preprocessing.enrichment import build_enricher

    corpus_dir = ROOT / "docs" / corpus
    files = sorted(corpus_dir.glob("*.txt"))
    if not files:
        print(f"找不到语料文件：{corpus_dir}")
        return 2

    # 每份样本取不同文件的**不同偏移**，保证 payload 各不相同 → 全部 cache miss
    jobs: list[tuple[str, str]] = []
    for i in range(requests):
        path = files[i % len(files)]
        text = path.read_text(encoding="utf-8")
        if len(text) < 700:
            offset = 0
        else:
            offset = (len(text) - 620) * ((i // len(files) + 1) / (requests // len(files) + 2))
            offset = int(max(0, min(offset, len(text) - 620)))
        jobs.append((path.name, text[offset: offset + 600]))

    # 每个线程一个 enricher 实例：共享实例也安全（内部有锁），但独立实例更贴近
    # 真实建库时"每章一个线程池、共用同一个 enricher"的竞争形态。
    enricher = build_enricher(enabled=True)
    assert enricher is not None

    print(f"[并发探针] 并发={concurrency}  请求数={len(jobs)}  model={enricher.model}")
    print("           这些请求会真的调用 API 并写入富化缓存（不算浪费，后续建库直接复用）。")
    print()

    latencies: list[float] = []
    failures: list[str] = []
    empty: list[str] = []

    def one(job: tuple[str, str]) -> tuple[float, str, bool]:
        name, sample = job
        started = time.monotonic()
        try:
            result = enricher.enrich_chunk(
                chapter_title=f"并发探针/{name}",
                text=sample,
                fallback_keywords=[],
                fallback_metadata={},
            )
        except Exception as exc:  # noqa: BLE001
            return time.monotonic() - started, f"{type(exc).__name__}", False
        ok = bool(result.used_llm)
        return time.monotonic() - started, name, ok

    wall_started = time.monotonic()
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [executor.submit(one, job) for job in jobs]
        for future in as_completed(futures):
            latency, detail, ok = future.result()
            if ok:
                latencies.append(latency)
            elif ":" in detail and detail.split(":", 1)[0].endswith("Error"):
                failures.append(f"{detail}（{latency:.1f}s）")
            else:
                empty.append(detail)
    wall = time.monotonic() - wall_started

    print(f"墙钟 {wall:.1f}s  成功 {len(latencies)}/{len(jobs)}  "
          f"抛出异常 {len(failures)}  未返回富化 {len(empty)}")
    if latencies:
        latencies.sort()

        def pct(p: float) -> float:
            return latencies[min(len(latencies) - 1, int(len(latencies) * p))]

        print(f"延迟 p50={pct(0.5):.1f}s  p90={pct(0.9):.1f}s  max={latencies[-1]:.1f}s  "
              f"均值={statistics.mean(latencies):.1f}s")
        print(f"实测吞吐 ≈ {len(latencies) / wall:.2f} req/s")
    for line in failures[:8]:
        print(f"  ❌ {line}")
    for name in empty[:8]:
        print(f"  ⚠️ 无富化结果：{name}")

    print()
    if failures and not latencies:
        print("结论：这个并发下全线失败，**降低并发**再试。")
        return 1
    if failures:
        print("结论：出现失败但仍有成功——属于边界水位，建库请用**更低的并发**，"
              "或确认重试次数够用。")
        return 1
    if empty:
        print("结论：请求都通了（没抛异常），但有请求没返回可用富化——"
              "这更像模型输出格式问题，不是限流。")
    print("结论：该并发下无失败，可以用来建库。想更快可再往上试一档。")
    return 0


# --------------------------------------------------------------------------- #
# 建库
# --------------------------------------------------------------------------- #
def _corpus_total_chars(files) -> int:
    """统计正文总字符数。

    语料不保证是 UTF-8（``docs/哈利波特`` 就是 GBK），所以必须复用 pipeline 那套
    编码探测，否则脚本会在**统计阶段**就 UnicodeDecodeError —— 而真正干活的
    ``_read_text_with_fallback`` 明明能读。
    """
    from preprocessing.pipeline import _read_text_with_fallback  # noqa: PLC0415

    return sum(len(_read_text_with_fallback(path)[0]) for path in files)


def run_build(
    corpus: str,
    *,
    limit: int | None,
    progress_step: int,
    auto_retry: int,
    use_llm_enrichment: bool = True,
) -> int:
    from knowledge_base.service import build_corpus_vector_db, get_corpus_txt_files, update_corpus_vector_db_incremental
    from retrieval import close_vector_db

    files = get_corpus_txt_files(corpus)
    all_count = len(files)
    if limit:
        files = files[:limit]
    if not files:
        print(f"语料 '{corpus}' 下没有 .txt 文件（docs/{corpus}/）")
        return 2

    total_chars = _corpus_total_chars(files)
    print(f"[建库] corpus={corpus}  文件 {len(files)}/{all_count}  正文 {total_chars:,} 字符")
    if limit and limit < all_count:
        print(f"       --limit {limit}：仅增量更新前 {limit} 个文件，保留其他已入库文件。")
    print()

    last_bucket = -1

    def on_progress(percent: int, message: str) -> None:
        nonlocal last_bucket
        bucket = percent // max(1, progress_step)
        if bucket != last_bucket or percent >= 100:
            last_bucket = bucket
            print(f"  [{percent:3d}%] {message}")

    # 「整轮重试」而不是「单请求重试」：pipeline 里任一 future 抛异常会 cancel 掉
    # 其余所有 future，单点失败就是整场中止。但富化结果都按内容哈希落了盘，
    # 所以重跑时已完成的块是 0 秒的缓存命中——重跑等价于「从断点续上」。
    attempts = max(1, auto_retry)
    for attempt in range(1, attempts + 1):
        if attempt > 1:
            print(f"\n[重试 {attempt}/{attempts}] 上一轮已完成的块走缓存，只补缺的部分…\n")
        started = time.monotonic()
        try:
            build = update_corpus_vector_db_incremental if limit else build_corpus_vector_db
            vector_db, documents, *_ = build(
                corpus,
                file_paths=files,
                use_llm_enrichment=use_llm_enrichment,
                progress_callback=on_progress,
            )
        except Exception as exc:  # noqa: BLE001
            elapsed = time.monotonic() - started
            print(f"\n❌ 第 {attempt} 轮建库失败（{elapsed / 60:.1f} 分钟）："
                  f"{type(exc).__name__}")
            print("   如有中断的写入记录，请先运行 python build_db.py --recover。已完成的富化请求可以复用缓存。")
            if attempt < attempts:
                continue
            print("   重试次数已用尽。建议：降低 --concurrency 后重跑，"
                  "缓存会让它从断点续上。")
            return 1
        break

    elapsed = time.monotonic() - started

    enriched = sum(1 for d in documents if d.metadata.get("llm_enriched"))
    chunks = len(documents)
    docs = len({d.metadata.get("doc_id") for d in documents})
    print()
    print("=" * 72)
    print(f"✅ 建库完成：{chunks:,} 块 / {docs} 个文档，耗时 {elapsed / 60:.1f} 分钟")
    if use_llm_enrichment:
        print(f"   LLM 富化覆盖：{enriched:,}/{chunks:,}"
              f"（{100 * enriched / max(1, chunks):.1f}%）")
    else:
        print("   LLM 富化：已关闭（--no-enrichment，排序特征只剩规则抽取的那部分）")
    print(f"   平均每块 {total_chars / max(1, chunks):.0f} 字符")
    print(f"   平均每块耗时 {elapsed / max(1, chunks) * 1000:.0f} ms")
    if use_llm_enrichment and enriched < chunks:
        print("   ⚠️ 有块没被富化——多为富化结果为空（LLM 未返回关键词等），"
              "或 RAG_PREPROCESS_ALLOW_FALLBACK 让失败静默降级。")
    print("   下一步：python eval/runners/import_clongeval.py --phase fill"
          f" --corpus-name {corpus}")
    print("=" * 72)

    close_vector_db(vector_db)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="按 corpus 粒度安全建库（绝不重建整库）+ 建库前连通性探针"
    )
    parser.add_argument("--corpus", required=True, help="corpus 名（= docs/ 下的目录名）")
    parser.add_argument("--probe", action="store_true", help="只做 1 次 LLM 富化探针，不碰向量库")
    parser.add_argument("--probe-index", type=int, default=0, help="探针取样第几个文件（0 起）")
    parser.add_argument("--probe-concurrency", type=int, default=0,
                        help="并发探针：以此并发发 N 次请求，量出安全水位（不碰向量库）")
    parser.add_argument("--probe-requests", type=int, default=48,
                        help="并发探针的总请求数（默认 48）")
    parser.add_argument("--env-local", action="store_true",
                        help="[兼容旧用法] 等价于 --provider agentrouter")
    parser.add_argument("--provider", choices=sorted(PROVIDERS), default="env",
                        help="富化走谁：" + "；".join(f"{k}={v['desc']}" for k, v in PROVIDERS.items()))
    parser.add_argument("--expect-host", default="auto",
                        help="校验 base_url 的 host；auto=按 provider 预设，none=跳过校验")
    parser.add_argument("--limit", type=int, default=None, help="只建前 N 个文件（小样验证）")
    parser.add_argument("--concurrency", type=int, default=8,
                        help="富化并发（默认 8；agentrouter 实测安全水位 32，64 会撞限流）")
    parser.add_argument("--max-retries", type=int, default=6,
                        help="单次富化的最大尝试次数（默认 6；退避 1/2/4/8/16s）")
    parser.add_argument("--auto-retry", type=int, default=3,
                        help="整轮建库失败时自动重跑的次数（默认 3；靠富化缓存从断点续上）")
    parser.add_argument("--progress-step", type=int, default=5, help="进度打印的百分比步长")
    parser.add_argument("--no-enrichment", action="store_true",
                        help="关闭 LLM 富化后再建库（只做规则抽取 + embedding）。"
                             "用于「无预处理」消融对照：此时不需要任何 chat 凭据，"
                             "也不再受 TPM 限流影响。")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 必须大于零")

    provider = "agentrouter" if (args.env_local and args.provider == "env") else args.provider
    expect_host = args.expect_host
    if expect_host == "auto":
        expect_host = PROVIDERS[provider].get("host") or "none"

    load_env(provider=provider)
    # 并发度必须在这里写死：PREPROCESS_CONCURRENCY 是 core.config 的模块级常量，
    # import 之后就固定了，之后再改环境变量不会生效。
    os.environ["RAG_PREPROCESS_CONCURRENCY"] = str(args.concurrency)
    # 重试次数同理。默认 3 次（退避 1s/2s）在并发 32 下不够：一次"三次都没成"
    # 就会抛 RuntimeError，而 pipeline 里某个 future 抛异常会取消其余所有 future，
    # 整场建库直接中止。多给几次退避，把"偶发抖动"和"真的挂了"区分开。
    os.environ["RAG_PREPROCESS_MAX_RETRIES"] = str(args.max_retries)

    if args.no_enrichment:
        os.environ["RAG_PREPROCESS_USE_DEEPSEEK"] = "false"
        print("[模式] --no-enrichment：关闭 LLM 富化，只做规则抽取 + embedding。")
    else:
        print(f"[provider] {provider} —— {PROVIDERS[provider]['desc']}")
        if not print_diagnostics(expect_host=expect_host):
            return 3

    if args.probe_concurrency:
        return run_concurrency_probe(
            args.corpus,
            concurrency=args.probe_concurrency,
            requests=args.probe_requests,
        )
    if args.probe:
        return run_probe(args.corpus, args.probe_index)
    from core.config import CHROMA_DB_DIR, PROCESSED_DIR
    from knowledge_base.transactions import application_lock

    with application_lock(PROCESSED_DIR, CHROMA_DB_DIR):
        return run_build(
            args.corpus,
            limit=args.limit,
            progress_step=args.progress_step,
            auto_retry=args.auto_retry,
            use_llm_enrichment=not args.no_enrichment,
        )


if __name__ == "__main__":
    raise SystemExit(main())
