#!/usr/bin/env bash
# 等 ctx / ctxkw 建库完成 → 校验库完整性 → 串行跑完 A 批 + C 批扫描。
#
# 为什么串起来：建库烧 embedding 额度、扫描烧 rerank 额度,两者并行会互相触发 429
# (见 SKILL 第九节)。串起来既安全又不用人盯着。
#
# 校验失败会打印 VERIFY_FAILED 并退出 —— **绝不在不完整的库上跑对比**,
# 否则 gold_chunk_id 对不上,指标会以"召回失败"的方式静默变差。
set -u
cd "$(dirname "$0")/../.."

BUILD_LOG="${BUILD_LOG:-/tmp/build_ctx_final.log}"
EXPECTED=8296   # chroma_db 全量块数(5 语料)

echo "等待建库完成（$BUILD_LOG）..."
for _ in $(seq 1 180); do
  if grep -q "ALL_BUILDS_DONE" "$BUILD_LOG" 2>/dev/null; then
    echo "建库已完成"
    break
  fi
  sleep 10
done

if ! grep -q "ALL_BUILDS_DONE" "$BUILD_LOG" 2>/dev/null; then
  echo "BUILD_TIMEOUT: 建库在等待窗口内没有完成"
  tail -20 "$BUILD_LOG"
  exit 1
fi

echo
echo "校验向量库完整性（期望每个库 $EXPECTED 块）..."
.venv/Scripts/python.exe - "$EXPECTED" <<'PY'
import sys
import chromadb
sys.path.insert(0, ".")
from core.config import CHROMA_COLLECTION_NAME as C

expected = int(sys.argv[1])
ok = True
for db in ["chroma_db_ctx", "chroma_db_ctxkw", "chroma_db_kwtext"]:
    try:
        col = chromadb.PersistentClient(path=db).get_collection(C)
        n = col.count()
    except Exception as exc:
        print(f"  {db:18s} 读取失败: {exc}")
        ok = False
        continue
    flag = "OK" if n == expected else "不完整"
    print(f"  {db:18s} {n:5d} 块  [{flag}]")
    if n != expected:
        ok = False
if not ok:
    print("VERIFY_FAILED")
    sys.exit(1)
print("VERIFY_OK")
PY

if [ $? -ne 0 ]; then
  echo "VERIFY_FAILED: 库不完整,终止扫描"
  exit 1
fi

echo
bash eval/runners/run_compare_suite.sh A1 A0 A2 A3
echo
bash eval/runners/run_compare_suite.sh C

echo
echo "ALL_SWEEPS_DONE"
