#!/usr/bin/env bash
# 一组串行执行的对比扫描。回答的问题:
#
#   A0. 把富化产物写进**文档文本**、让 where_document=$contains 那条关键词召回也能
#       命中摘要/人物/关键词 —— 有没有提升?(零 embedding 成本,复用源库向量)
#   A1. 纯正文 embedding(生产现状),作为所有对比的基准
#   A2. 把富化前置进 embedding 文本(ctx:摘要+人物+关系)
#   A3. 在 A2 之上再加 keywords+locations
#   B.  chunk size 取 500 / 800 / 1200 哪个好
#   C.  重排池(rerank_top_n)要不要放大?fetch_k 配多大?
#
# 方法学提醒（很重要）
# -------------------
# * ``baseline``(不重排)下比 plain vs kwtext 是**干净隔离**:两者向量逐位相同,
#   唯一变量就是"库里存的文本里有没有富化"。这一行才是"关键词召回能不能用上
#   metadata"的正确答案。
# * ``rerank_only`` 下比会**混入第二个变量**:跨编码器读的是 ``page_content``,
#   kwtext 库里的文本也带上了富化前置,所以重排的输入本身变了。结论要标注清楚,
#   不能把它当纯关键词路径的因果证据。
#
# **必须串行**:SiliconFlow 的 /v1/rerank 与 /v1/embeddings 都有 TPM 限流。
# 两个扫描并行跑会互相触发 429,导致重排分数大面积拿不到、被降级成 0,结果直接
# 失真(已实测踩过,见 eval/sweeps 里 rerank_top_n=0 那批脏数据)。
# 扫描脚本现在会把"重排异常"计数打进表格,降级的行会显式标 ⚠️。
#
# 全程零成本:embedding 走免费 bge-m3,rerank 走免费 BAAI/bge-reranker-v2-m3,
# retrieval 语义下不调任何判分模型。
#
# 用法:
#   bash eval/runners/run_compare_suite.sh              # 跑全部
#   bash eval/runners/run_compare_suite.sh A0 A1 C      # 只跑指定阶段

set -u
cd "$(dirname "$0")/../.."

PY=".venv/Scripts/python.exe"
SWEEP="$PY -u eval/runners/sweep_retrieval.py"
CORPORA=(哈利波特 魔戒 "败犬女主太多啦!" 美国众神 冰与火之歌)
CORPUS_ARGS=()
for c in "${CORPORA[@]}"; do
  CORPUS_ARGS+=(--corpus "$c")
done

# 想跑的阶段;不带参数就是全部
if [ "$#" -gt 0 ]; then
  STAGES=("$@")
else
  STAGES=(A1 A0 A2 A3 B C)
fi

has() {
  for s in "${STAGES[@]}"; do [ "$s" = "$1" ] && return 0; done
  return 1
}

step() {
  echo
  echo "############################################################################"
  echo "##  $*"
  echo "############################################################################"
}

# --------------------------------------------------------------------------- #
if has A1; then
step "A1  纯正文 embedding（生产现状，所有对比的基准）"
PYTHONPATH=. $SWEEP "${CORPUS_ARGS[@]}" --presets baseline,rerank_only --tag A1_plain
fi

if has A0; then
step "A0  kwtext：向量不动，把富化写进文档文本（零成本，隔离关键词召回路径）"
RAG_CHROMA_DB_DIR=chroma_db_kwtext PYTHONPATH=. $SWEEP "${CORPUS_ARGS[@]}" \
  --presets baseline,rerank_only --tag A0_kwtext
fi

if has A2; then
step "A2  ctx：摘要+人物+关系 前置进 embedding"
RAG_CHROMA_DB_DIR=chroma_db_ctx PYTHONPATH=. $SWEEP "${CORPUS_ARGS[@]}" \
  --presets baseline,rerank_only --tag A2_ctx
fi

if has A3; then
step "A3  ctxkw：在 ctx 之上再加 keywords+locations"
RAG_CHROMA_DB_DIR=chroma_db_ctxkw PYTHONPATH=. $SWEEP "${CORPUS_ARGS[@]}" \
  --presets baseline,rerank_only --tag A3_ctxkw
fi

if has B; then
step "B1  chunk size 500（无富化对照）"
RAG_CHROMA_DB_DIR=chroma_db_raw PYTHONPATH=. $SWEEP --corpus 哈利波特 \
  --presets baseline,rerank_only --tag B1_cs500

step "B2  chunk size 800"
RAG_CHROMA_DB_DIR=chroma_db_cs800 PYTHONPATH=. $SWEEP --corpus 哈利波特.cs800 \
  --presets baseline,rerank_only --tag B2_cs800

step "B3  chunk size 1200"
RAG_CHROMA_DB_DIR=chroma_db_cs1200 PYTHONPATH=. $SWEEP --corpus 哈利波特.cs1200 \
  --presets baseline,rerank_only --tag B3_cs1200
fi

if has C; then
step "C  重排池大小：fetch_k × rerank_top_n（top_n=0 表示全部候选都重排）"
PYTHONPATH=. $SWEEP "${CORPUS_ARGS[@]}" --presets baseline \
  --grid '{"fetch_k":[40,100,200],"rerank_enabled":[true],"rerank_weight":[1.0],"rerank_top_n":[20,40,0]}' \
  --tag C_topn
fi

echo
echo "全部完成。结果在 eval/sweeps/"
