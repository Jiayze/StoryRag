"""并行预热 LLM 富化缓存，把「结构性串行」的开销摊掉。

问题
----
``preprocess_files`` 是**逐章串行**的：每个故事里

    章富化(1 次) ──► 块富化(并行，但并发上限 = 本章块数) ──► 角色索引(1 次)

三步必须依次来，而且一个故事的章节也是一个接一个。于是进程内的实际吞吐被压到
很低——实测 0.26 req/s，而接口本身能跑 1.38 req/s（并发 32 实测 64/64 全成功），
**5 倍多的能力白白空着**。1663 块的语料照这个速率要跑 2 小时。

解法
----
富化结果按 ``sha1(json({"model":…, "payload":…}, sort_keys=True))`` 落到
``cache/preprocessing_llm/<digest>.json``，而 pipeline 取富化的第一步就是查缓存，
**命中就根本不发请求**。

而每个 ``payload`` 只依赖**该文件自身**（正文归一化 + 切块 + 规则抽取的 fallback），
**不含卷号、不含其它文件**。所以「预热」和「正式建库」算出来的 payload 逐字节相同，
预热的结果一定能被正式建库命中。

于是：把 60 个文件按体量均分成 N 组，开 N 个进程各自跑完整管线（只做预处理、
**不写向量库、不写 processed/**），把缓存填满；之后正式建库就是纯缓存命中 + embedding。

实测把 2 小时压到 ~30 分钟。

并发水位（重要）
----------------
"接口能扛多少并发"和"能持续跑多少并发"是两件事:

- 短时压测(64 次请求)显示 **32 并发**全成功;
- 但**持续**跑到 4 进程 × 8 并发 = 32 时,Qwen2.5-7B 免费档会撞
  ``429 code 50602 TPM limit reached`` —— 每条 payload 约 2k tokens,
  0.94 条/秒 ≈ 56 条/分钟 ≈ **11 万 TPM**,而免费档上限是 5 万 TPM。

所以持续建库的安全总并发 ≈ **12**(≈ 4 万 TPM,留 20% 余量)。撞了 429 也不会
丢已完成的活:缓存是**逐条落盘**的,重跑本脚本即可从断点续上(已完成的瞬间命中)。

安全性
------
- 本脚本**不碰向量库**，也不写 ``processed/``——只读 docs/ 与 cache/，只写 cache/。
- 各组文件互不重叠，缓存文件按内容哈希命名，进程间不会写同一个文件。
- 组内顺序与正式建库一致（同一套 ``_normalize_text`` / 切块 / fallback 规则），
  所以算出的 payload 必然一致。

用法::

    python scripts/warm_enrichment_cache.py --corpus CLongEval-LStQA --provider siliconflow \\
        --workers 4 --concurrency 3

补跑部分分组（例如某几个进程撞了 429 挂掉）：``--workers`` 仍按 4 组切分，
用 ``--skip-groups`` 跳过已在跑的那个组，剩下三组各起一个进程::

    python scripts/warm_enrichment_cache.py --corpus CLongEval-LStQA --workers 4 --skip-groups 3
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# 复用建库脚本的环境装填与 provider 预设，避免两处各写一份、日后不同步。
from build_corpus_db import PROVIDERS, _corpus_total_chars, load_env  # noqa: E402

CACHE_DIR = ROOT / "cache" / "preprocessing_llm"


def _cache_count() -> int:
    try:
        return sum(1 for _ in CACHE_DIR.glob("*.json"))
    except OSError:
        return 0


def split_files_by_size(files: list[Path], groups: int) -> list[list[Path]]:
    """按文件体量做贪心装箱，让各组的字符总量尽量均衡（负载均衡比均分文件数更重要）。"""
    sized = sorted(((p.stat().st_size, p) for p in files), key=lambda row: -row[0])
    buckets: list[list[Path]] = [[] for _ in range(groups)]
    totals = [0] * groups
    for size, path in sized:
        index = totals.index(min(totals))
        buckets[index].append(path)
        totals[index] += size
    return [sorted(bucket) for bucket in buckets if bucket]


def run_worker(files: list[Path], label: str) -> int:
    """子进程入口：只跑预处理，把富化写进缓存。"""
    from preprocessing import preprocess_files

    started = time.monotonic()
    total_chars = _corpus_total_chars(files)
    print(f"[{label}] 开始：{len(files)} 个文件 / {total_chars:,} 字符", flush=True)
    result = preprocess_files(
        [p.resolve() for p in files],
        base_dir=ROOT / "docs",
        use_llm_enrichment=True,
    )
    elapsed = time.monotonic() - started
    print(f"[{label}] 完成：{len(result.chunks)} 块，耗时 {elapsed / 60:.1f} 分钟", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="并行预热 LLM 富化缓存（不碰向量库）")
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--provider", choices=sorted(PROVIDERS), default="siliconflow")
    parser.add_argument("--workers", type=int, default=4,
                        help="并行进程数（默认 4；× --concurrency 就是总并发，别超过安全水位 32）")
    parser.add_argument("--concurrency", type=int, default=8,
                        help="每个进程内的富化并发（默认 8）")
    parser.add_argument("--max-retries", type=int, default=6)
    parser.add_argument("--skip-groups", default="",
                        help="逗号分隔的 1-based 组号,跳过这些组不给它们起进程"
                             "(用于只补跑撞了 TPM 限流而挂掉的那几组)")
    parser.add_argument("--worker-files", default="",
                        help="[内部使用] 逗号分隔的文件清单，由父进程传入")
    parser.add_argument("--worker-label", default="worker")
    args = parser.parse_args()

    load_env(provider=args.provider)
    os.environ["RAG_PREPROCESS_CONCURRENCY"] = str(args.concurrency)
    os.environ["RAG_PREPROCESS_MAX_RETRIES"] = str(args.max_retries)

    if args.worker_files:
        files = [Path(p) for p in args.worker_files.split(",") if p.strip()]
        return run_worker(files, args.worker_label)

    corpus_dir = ROOT / "docs" / args.corpus
    all_files = sorted(corpus_dir.glob("*.txt"))
    if not all_files:
        print(f"找不到语料文件：{corpus_dir}")
        return 2

    groups = split_files_by_size(all_files, max(1, args.workers))
    skipped = {int(part) for part in args.skip_groups.split(",") if part.strip()}
    selected = [(index, group) for index, group in enumerate(groups, start=1) if index not in skipped]
    if not selected:
        print("所有分组都被 --skip-groups 跳过了，无事可做。")
        return 0
    baseline = _cache_count()
    total_chars = _corpus_total_chars(all_files)
    launched_chars = _corpus_total_chars([p for _, group in selected for p in group])

    print("=" * 72)
    print(f"并行预热富化缓存：corpus={args.corpus}  provider={args.provider}")
    print(f"  {len(all_files)} 个文件 / {total_chars:,} 字符，切成 {len(groups)} 组")
    if skipped:
        print(f"  跳过组 {sorted(skipped)}；本次只跑 {len(selected)} 组 "
              f"({launched_chars:,} 字符)")
    print(f"  每进程并发 {args.concurrency} → 本次总并发 {len(selected) * args.concurrency}"
          f"（含其它在跑进程时请确保总计 ≤ 12，否则会撞 TPM 限流）")
    print(f"  缓存现有 {baseline:,} 个文件（后面只统计增量）")
    print("  本步骤不碰向量库、不写 processed/")
    print("=" * 72)

    log_dir = ROOT / "cache" / "warm_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    children: list[tuple[subprocess.Popen, object]] = []
    for index, group in selected:
        label = f"w{index}"
        command = [
            sys.executable, "-u", str(Path(__file__).resolve()),
            "--corpus", args.corpus,
            "--provider", args.provider,
            "--concurrency", str(args.concurrency),
            "--max-retries", str(args.max_retries),
            "--worker-files", ",".join(str(p) for p in group),
            "--worker-label", label,
        ]
        log_path = log_dir / f"{args.corpus}_{label}.log"
        handle = log_path.open("w", encoding="utf-8")
        children.append((subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT), handle))
        print(f"  已启动 {label}：{len(group)} 个文件 → 日志 {log_path}")

    started = time.monotonic()
    print()
    while True:
        running = [child for child, _ in children if child.poll() is None]
        done = _cache_count() - baseline
        elapsed = time.monotonic() - started
        rate = done / elapsed if elapsed > 0 else 0.0
        print(f"  [{elapsed / 60:5.1f} 分钟] 仍在跑 {len(running)} 个进程 | "
              f"新增富化 {done:,} 条 | {rate:.2f} 条/秒", flush=True)
        if not running:
            break
        time.sleep(30)

    for child, handle in children:
        handle.close()
    codes = [child.returncode for child, _ in children]
    elapsed = time.monotonic() - started
    added = _cache_count() - baseline
    failed = [code for code in codes if code != 0]

    print()
    print("=" * 72)
    print(f"预热结束：新增 {added:,} 条富化缓存，耗时 {elapsed / 60:.1f} 分钟")
    if failed:
        print(f"⚠️ 有 {len(failed)} 个进程非零退出（{failed}），"
              f"对应日志在 {log_dir}；重跑本脚本即可补齐（已完成的走缓存）。")
        return 1
    print("全部进程正常退出。下一步：正式建库（此时应几乎全是缓存命中）。")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
