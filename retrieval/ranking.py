from __future__ import annotations

import re
from threading import Event

from langchain_chroma import Chroma
from langchain_core.documents import Document

from core import get_logger, raise_if_cancelled
from core.settings import get_settings
from core.text import append_without_overlap
from storage.vector_repo import ChromaRepository

from .config import (
    DEFAULT_DENSE_WEIGHT,
    DEFAULT_EXACT_KEYWORD_FIRST,
    DEFAULT_FETCH_K,
    DEFAULT_KEYWORD_FETCH_K,
    DEFAULT_LEXICAL_WEIGHT,
    DEFAULT_MAX_DISTANCE,
    DEFAULT_MAX_KEYWORDS,
    DEFAULT_METADATA_WEIGHT,
    DEFAULT_MIN_HYBRID_SCORE,
    DEFAULT_POSITION_WEIGHT,
    DEFAULT_RELATION_WEIGHT,
    DEFAULT_RERANK_ENABLED,
    DEFAULT_RERANK_FUSION,
    DEFAULT_RERANK_MODEL,
    DEFAULT_RERANK_TIMEOUT,
    DEFAULT_RERANK_TOP_N,
    DEFAULT_RERANK_WEIGHT,
    DEFAULT_SUMMARY_WEIGHT,
    DEFAULT_TOP_K,
)
from .metadata import metadata_list, restore_runtime_metadata, verified_expansion_bounds
from .models import QueryPlan, RankedChunk, RankingWeights, RetrievalResult
from .query import (
    analyze_query,
    extract_keywords,
    is_relation_query,
    load_relation_index,
    relation_intent_types,
)
from .reading import in_scope, limit_filter, reading_limit
from .reranking import rerank_documents
from .utils import char_grams, document_key, normalize_for_lexical, too_similar
from .vectorstore import (
    embed_query_once,
    similarity_search_with_score_by_embedding,
)

logger = get_logger(__name__)


def retrieve_context(
    db: Chroma,
    query: str,
    corpus_names: list[str] | None = None,
    search_scope: dict | None = None,
    top_k: int = DEFAULT_TOP_K,
    fetch_k: int = DEFAULT_FETCH_K,
    keyword_fetch_k: int = DEFAULT_KEYWORD_FETCH_K,
    max_keywords: int = DEFAULT_MAX_KEYWORDS,
    dense_weight: float = DEFAULT_DENSE_WEIGHT,
    lexical_weight: float = DEFAULT_LEXICAL_WEIGHT,
    metadata_weight: float = DEFAULT_METADATA_WEIGHT,
    summary_weight: float = DEFAULT_SUMMARY_WEIGHT,
    relation_weight: float = DEFAULT_RELATION_WEIGHT,
    position_weight: float = DEFAULT_POSITION_WEIGHT,
    min_hybrid_score: float = DEFAULT_MIN_HYBRID_SCORE,
    max_distance: float | None = DEFAULT_MAX_DISTANCE,
    exact_keyword_first: bool = DEFAULT_EXACT_KEYWORD_FIRST,
    expand_neighbors: bool | None = None,
    query_plan: QueryPlan | None = None,
    use_llm_enrichment: bool | None = None,
    model: str | None = None,
    # --- 第 6 路:cross-encoder 重排(默认关闭) ---
    rerank_enabled: bool = DEFAULT_RERANK_ENABLED,
    rerank_weight: float = DEFAULT_RERANK_WEIGHT,
    rerank_top_n: int = DEFAULT_RERANK_TOP_N,
    rerank_fusion: str = DEFAULT_RERANK_FUSION,
    rerank_model: str = DEFAULT_RERANK_MODEL,
    rerank_timeout: float = DEFAULT_RERANK_TIMEOUT,
    diagnostics: dict[str, list[str]] | None = None,
    *,
    cancel_event: Event | None = None,
) -> RetrievalResult:
    raise_if_cancelled(cancel_event)
    # 仅在评测显式请求时记录阶段块 ID，不保存正文或改变排序。
    if diagnostics is not None:
        diagnostics.clear()
    scope_corpora = _scope_corpus_names(search_scope) or (corpus_names or [])
    limited = reading_limit(search_scope) is not None
    query_plan = query_plan or analyze_query(
        query,
        max_keywords=max_keywords,
        model=model,
        corpus_names=scope_corpora,
        use_llm_enrichment=use_llm_enrichment,
        restrict_to_query=limited,
        cancel_event=cancel_event,
    )
    raise_if_cancelled(cancel_event)
    collection_count = _collection_count(db)
    if collection_count <= 0:
        return RetrievalResult(
            query=query,
            retrieval_query=query_plan.retrieval_query,
            keywords=query_plan.keywords,
            query_plan=query_plan,
            chunks=[],
        )

    safe_fetch_k = min(max(fetch_k, top_k), collection_count)
    safe_keyword_fetch_k = min(keyword_fetch_k, collection_count)
    candidates: dict[str, tuple[Document, float | None]] = {}
    metadata_filter = _and_filter([
        _search_scope_filter(search_scope) or _corpus_filter(corpus_names or []), limit_filter(search_scope)
    ])
    has_manual_volume_filter = _has_manual_volume_filter(search_scope)
    query_embedding = embed_query_once(db, query_plan.retrieval_query)
    raise_if_cancelled(cancel_event)

    dense_results = similarity_search_with_score_by_embedding(
        db,
        query_embedding,
        k=safe_fetch_k,
        filter=metadata_filter or None,
    )
    raise_if_cancelled(cancel_event)
    _merge_candidates(candidates, dense_results, source="dense")

    volume_filter = None if has_manual_volume_filter else _target_volume_filter(query_plan, metadata_filter)
    if volume_filter:
        try:
            volume_results = similarity_search_with_score_by_embedding(
                db,
                query_embedding,
                k=min(max(top_k * 4, 12), collection_count),
                filter=volume_filter,
            )
            _merge_candidates(candidates, volume_results, source="volume")
        except Exception:
            logger.warning("分卷过滤检索失败,跳过该路召回", exc_info=True)

    for keyword in query_plan.keywords:
        raise_if_cancelled(cancel_event)
        try:
            keyword_results = _filtered_keyword_search(
                db,
                query_embedding,
                keyword,
                safe_keyword_fetch_k,
                metadata_filter,
            )
        except Exception:
            logger.warning("关键词 %r 检索失败,跳过", keyword, exc_info=True)
            continue
        _merge_candidates(candidates, keyword_results, source="keyword")

    raise_if_cancelled(cancel_event)
    lexical_anchor_terms = _lexical_anchor_terms(query_plan)
    event_signal_terms = _event_signal_terms(query_plan)
    if len(lexical_anchor_terms) >= 2:
        try:
            anchor_results = _filtered_multi_keyword_search(
                db,
                query_embedding,
                lexical_anchor_terms,
                min(max(keyword_fetch_k * 3, top_k * 6, 24), collection_count),
                metadata_filter,
            )
            _merge_candidates(candidates, anchor_results, source="keyword_combo")
            exact_anchor_results = _exact_multi_keyword_search(
                db,
                lexical_anchor_terms,
                metadata_filter,
                limit=max(safe_fetch_k * 3, 120),
            )
            _merge_candidates(candidates, exact_anchor_results, source="keyword_combo")
        except Exception:
            logger.warning("组合关键词检索失败,跳过该路召回", exc_info=True)

    if limited:
        # Filter before reranking, even when a backend does not honor its filter.
        candidates = {key: pair for key, pair in candidates.items() if in_scope(pair[0].metadata, search_scope)}
    if diagnostics is not None:
        diagnostics["merged_candidates"] = [
            str(doc.metadata.get("chunk_id") or doc.id or "") for doc, _ in candidates.values()
        ]
    ranked = _rank_candidates(
        candidates.values(),
        query_plan=query_plan,
        weights=_select_ranking_weights(
            query_plan,
            dense_weight,
            lexical_weight,
            metadata_weight,
            summary_weight,
            relation_weight,
            position_weight,
        ),
        max_distance=max_distance,
        lexical_anchor_terms=lexical_anchor_terms,
        event_signal_terms=event_signal_terms,
        relation_index={} if limited else load_relation_index(scope_corpora),
        rerank_enabled=rerank_enabled,
        rerank_weight=rerank_weight,
        rerank_top_n=rerank_top_n,
        rerank_fusion=rerank_fusion,
        rerank_model=rerank_model,
        rerank_timeout=rerank_timeout,
        diagnostics=diagnostics,
        cancel_event=cancel_event,
    )
    ranked = [item for item in ranked if item.score >= min_hybrid_score]
    if diagnostics is not None:
        diagnostics["post_filter"] = _diagnostic_ids(ranked)
    if exact_keyword_first:
        ranked = _prioritize_keyword_hits(
            ranked,
            query_plan,
            preserve_direct_event=bool(event_signal_terms and len(lexical_anchor_terms) >= 2),
        )
    if diagnostics is not None:
        diagnostics["post_priority"] = _diagnostic_ids(ranked)
    ranked = _select_diverse(ranked, top_k=top_k)
    if diagnostics is not None:
        diagnostics["selected_top_k"] = _diagnostic_ids(ranked)
    if expand_neighbors is None:
        expand_neighbors = get_settings().expand_neighbors
    if expand_neighbors:
        ranked = _expand_with_adjacent_chunks(
            db, ranked, query=query, top_k=top_k, model=model, search_scope=search_scope,
        )
    raise_if_cancelled(cancel_event)
    if diagnostics is not None:
        diagnostics["final_output"] = _diagnostic_ids(ranked)

    return RetrievalResult(
        query=query,
        retrieval_query=query_plan.retrieval_query,
        keywords=query_plan.keywords,
        query_plan=query_plan,
        chunks=ranked,
    )


def _diagnostic_ids(ranked: list[RankedChunk]) -> list[str]:
    """诊断阶段保留有序块 ID，避免复制候选正文。"""
    return [str(item.document.metadata.get("chunk_id") or item.document.id or "") for item in ranked]


def _rank_candidates(
    docs_and_scores,
    *,
    query_plan: QueryPlan,
    weights: RankingWeights,
    max_distance: float | None,
    lexical_anchor_terms: list[str] | None = None,
    event_signal_terms: tuple[str, ...] = (),
    relation_index: dict[str, dict[str, object]] | None = None,
    rerank_enabled: bool = False,
    rerank_weight: float = 0.0,
    rerank_top_n: int = DEFAULT_RERANK_TOP_N,
    rerank_fusion: str = DEFAULT_RERANK_FUSION,
    rerank_model: str = DEFAULT_RERANK_MODEL,
    rerank_timeout: float = DEFAULT_RERANK_TIMEOUT,
    diagnostics: dict[str, list[str]] | None = None,
    cancel_event: Event | None = None,
) -> list[RankedChunk]:
    docs_and_scores = list(docs_and_scores)
    if max_distance is not None:
        docs_and_scores = [
            (doc, distance)
            for doc, distance in docs_and_scores
            if distance is None or distance <= max_distance
        ]

    distances = [distance for _, distance in docs_and_scores if distance is not None]
    min_distance = min(distances) if distances else 0.0
    max_seen_distance = max(distances) if distances else min_distance
    distance_span = max(max_seen_distance - min_distance, 1e-9)

    ranked: list[RankedChunk] = []
    if relation_index is None:
        relation_index = load_relation_index()
    lexical_anchor_terms = lexical_anchor_terms or []
    # query 侧特征只依赖问题本身,与候选 doc 无关:循环前算一次,避免每候选重复跑
    # extract_keywords 的正则全扫与 char_grams(40~100 个候选 × 2 次调用)。
    query_keywords = extract_keywords(query_plan.original_query, max_keywords=12)
    query_grams = char_grams(normalize_for_lexical(query_plan.original_query), n=2)
    for doc, distance in docs_and_scores:
        raise_if_cancelled(cancel_event)
        if distance is None:
            dense_score = 0.0
        else:
            dense_score = 1.0 - ((distance - min_distance) / distance_span)
            dense_score = max(0.0, min(1.0, dense_score))

        lexical_score = _lexical_score(query_keywords, query_grams, doc.page_content)
        metadata = restore_runtime_metadata(doc.metadata or {})
        metadata_score = _metadata_score(query_plan, metadata)
        summary_score = _summary_score(query_keywords, query_grams, metadata)
        relation_score = _relation_score(query_plan, metadata, relation_index, doc.page_content)
        position_score = _position_score(query_plan, metadata)
        volume_score = _volume_score(query_plan, metadata)
        placeholder_penalty = _placeholder_penalty(query_plan, metadata, doc.page_content)
        character_list_bonus = _character_list_bonus(query_plan, metadata, doc.page_content)
        lexical_anchor_score = _lexical_anchor_score(lexical_anchor_terms, doc.page_content)
        event_signal_score = _event_signal_score(event_signal_terms, doc.page_content)
        direct_event_score = _direct_event_evidence_score(
            lexical_anchor_terms,
            event_signal_terms,
            doc.page_content,
        )
        temporal_bonus = _temporal_evidence_bonus(
            query_plan,
            metadata,
            lexical_anchor_score,
            event_signal_score,
        )
        score = (
            weights.dense * dense_score
            + weights.lexical * lexical_score
            + weights.metadata * metadata_score
            + weights.summary * summary_score
            + weights.relation * relation_score
            + weights.position * position_score
        )
        ranking_score = score + (
            0.18 * volume_score
            + 0.32 * lexical_anchor_score
            + 0.30 * event_signal_score
            + 0.55 * direct_event_score
            + temporal_bonus
            + character_list_bonus
            - placeholder_penalty
        )
        score = max(0.0, min(1.0, ranking_score))

        metadata["query_keywords"] = query_plan.keywords
        metadata["relation_score"] = relation_score
        metadata["volume_score"] = round(volume_score, 4)
        metadata["placeholder_penalty"] = round(placeholder_penalty, 4)
        metadata["character_list_bonus"] = round(character_list_bonus, 4)
        metadata["direct_event_score"] = round(direct_event_score, 4)
        relation_payload = relation_index.get(str(metadata.get("chunk_id", "")), {})
        if relation_payload:
            metadata["relation_persons"] = relation_payload.get("persons", [])
            metadata["relation_types"] = relation_payload.get("relation_types", [])
        ranked.append(
            RankedChunk(
                document=doc.model_copy(update={"metadata": metadata}),
                distance=distance,
                dense_score=dense_score,
                lexical_score=lexical_score,
                metadata_score=metadata_score,
                summary_score=summary_score,
                relation_score=relation_score,
                position_score=position_score,
                score=score,
                lexical_anchor_score=lexical_anchor_score,
                ranking_score=ranking_score,
            )
        )

    ranked.sort(key=lambda item: item.ranking_score, reverse=True)
    if diagnostics is not None:
        diagnostics["pre_rerank"] = _diagnostic_ids(ranked)
        diagnostics["rerank_input"] = []
    raise_if_cancelled(cancel_event)
    if _apply_rerank(
        ranked,
        query_plan.original_query,
        enabled=rerank_enabled,
        weight=rerank_weight,
        top_n=rerank_top_n,
        fusion=rerank_fusion,
        model=rerank_model,
        timeout=rerank_timeout,
        diagnostics=diagnostics,
        cancel_event=cancel_event,
    ):
        ranked.sort(key=lambda item: item.ranking_score, reverse=True)
    if diagnostics is not None:
        diagnostics["post_rerank"] = _diagnostic_ids(ranked)
    return ranked


def _apply_rerank(
    ranked: list[RankedChunk],
    query: str,
    *,
    enabled: bool,
    weight: float,
    top_n: int,
    fusion: str,
    model: str,
    timeout: float,
    diagnostics: dict[str, list[str]] | None = None,
    cancel_event: Event | None = None,
) -> bool:
    """级联精排:把融合分前 ``top_n`` 名送 cross-encoder,重排分并入 ``ranking_score``。

    为什么是"级联"而不是"替换"
    --------------------------
    cross-encoder 强在语义匹配、弱在没有结构化先验;现有手写融合刚好相反(别名词表、
    人物词频、卷章位置、相邻块、role index、LLM 关系都只有它知道)。所以正确做法是
    先在宽召回池上用廉价信号粗排,再用 cross-encoder 在 top-N 上精排。

    为什么只动 ``ranking_score``
    ---------------------------
    ``score`` 是准入键(``min_hybrid_score`` 过滤用的就是它),``ranking_score`` 只是
    排序键。只改后者能让重排影响"名次"而不影响"谁能进池子",避免重排把分数尺度
    整体压到阈值以下、静默清空结果集。

    ``blend`` 下 tail 的 rerank 分按 0 处理(重排没有给出任何正面证据),这样
    ``head`` 的最低分 = ``(1-w)*base_min_head`` 恰好 ≥ ``tail`` 的最高分
    ``(1-w)*base_max_tail``,不会出现"尾部未重排的候选反超头部"的假象。

    返回是否真的拿到了重排分(拿不到就保持原排序,不产生任何抖动)。
    """
    if not enabled or weight <= 0 or not ranked:
        return False

    ranked.sort(key=lambda item: item.ranking_score, reverse=True)
    head = ranked if top_n <= 0 else ranked[: max(1, int(top_n))]
    tail = ranked[len(head) :]
    if diagnostics is not None:
        diagnostics["rerank_input"] = _diagnostic_ids(head)

    scores = rerank_documents(
        query,
        [item.document.page_content for item in head],
        model=model,
        timeout=timeout,
        cancel_event=cancel_event,
    )
    raise_if_cancelled(cancel_event)
    if not any(score is not None for score in scores):
        return False

    mode = (fusion or "blend").strip().lower()
    ratio = max(0.0, min(1.0, weight)) if mode == "blend" else max(0.0, weight)

    for item in head:
        item.base_score = item.ranking_score
    for item, score in zip(head, scores, strict=False):
        if score is None:
            continue
        item.rerank_score = max(0.0, min(1.0, score))
    for position, index in enumerate(
        sorted(range(len(head)), key=lambda i: head[i].rerank_score, reverse=True),
        start=1,
    ):
        head[index].rerank_rank = position

    for item in head:
        if mode == "add":
            item.ranking_score = item.base_score + ratio * item.rerank_score
        else:
            item.ranking_score = (1.0 - ratio) * item.base_score + ratio * item.rerank_score
    if mode != "add":
        for item in tail:
            item.base_score = item.ranking_score
            item.ranking_score = (1.0 - ratio) * item.ranking_score

    return True


def _select_ranking_weights(
    query_plan: QueryPlan,
    dense_weight: float,
    lexical_weight: float,
    metadata_weight: float,
    summary_weight: float,
    relation_weight: float,
    position_weight: float,
) -> RankingWeights:
    weights = RankingWeights(
        dense=dense_weight,
        lexical=lexical_weight,
        metadata=metadata_weight,
        summary=summary_weight,
        relation=relation_weight,
        position=position_weight,
    )
    modes = set(query_plan.query_modes)
    if "relation" in modes:
        weights = RankingWeights(
            dense=weights.dense * 0.9,
            lexical=weights.lexical * 1.0,
            metadata=weights.metadata * 1.15,
            summary=weights.summary * 0.7,
            relation=max(weights.relation, 0.22),
            position=max(weights.position, 0.02),
        )
    elif "first_appearance" in modes or "chapter_locator" in modes:
        weights = RankingWeights(
            dense=weights.dense * 0.85,
            lexical=weights.lexical * 1.0,
            metadata=weights.metadata * 1.15,
            summary=weights.summary * 0.85,
            relation=weights.relation * 0.4,
            position=max(weights.position, 0.20),
        )
    elif "causal" in modes:
        weights = RankingWeights(
            dense=weights.dense * 0.95,
            lexical=weights.lexical * 1.0,
            metadata=weights.metadata * 1.0,
            summary=weights.summary * 1.25,
            relation=weights.relation * 1.1,
            position=weights.position,
        )
    elif len(query_plan.persons) >= 2:
        weights = RankingWeights(
            dense=weights.dense * 0.92,
            lexical=weights.lexical * 1.0,
            metadata=weights.metadata * 1.12,
            summary=weights.summary * 0.95,
            relation=max(weights.relation, 0.16),
            position=max(weights.position, 0.02),
        )
    total = weights.dense + weights.lexical + weights.metadata + weights.summary + weights.relation + weights.position
    if total <= 0:
        return RankingWeights(1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    return RankingWeights(
        dense=weights.dense / total,
        lexical=weights.lexical / total,
        metadata=weights.metadata / total,
        summary=weights.summary / total,
        relation=weights.relation / total,
        position=weights.position / total,
    )


def _metadata_score(query_plan: QueryPlan, metadata: dict) -> float:
    scores = [
        _overlap_ratio(query_plan.persons, metadata_list(metadata, "persons"), metadata_list(metadata, "chapter_persons")),
        _overlap_ratio(query_plan.locations, metadata_list(metadata, "locations"), metadata_list(metadata, "chapter_locations")),
        _overlap_ratio(query_plan.events, metadata_list(metadata, "events"), metadata_list(metadata, "chapter_events")),
        _overlap_ratio(query_plan.objects, metadata_list(metadata, "objects"), metadata_list(metadata, "chapter_objects")),
        _overlap_ratio(query_plan.keywords, metadata_list(metadata, "keywords"), metadata_list(metadata, "chapter_keywords")),
    ]
    if len(query_plan.persons) >= 2:
        scores.append(
            _overlap_ratio(
                query_plan.persons,
                metadata_list(metadata, "relation_persons"),
                metadata_list(metadata, "chapter_persons"),
            )
        )
    if query_plan.aliases:
        scores.append(
            _overlap_ratio(
                query_plan.aliases,
                metadata_list(metadata, "aliases"),
                metadata_list(metadata, "chapter_aliases"),
            )
        )
    if query_plan.target_roles:
        role_overlap = _role_metadata_score(query_plan, metadata)
        if role_overlap > 0:
            scores.append(role_overlap)
    usable_scores = [score for score in scores if score > 0]
    if not usable_scores:
        return 0.0
    base = sum(usable_scores) / len(usable_scores)
    if "relation" in set(query_plan.query_modes):
        relation_entity_bonus = _overlap_ratio(
            [*query_plan.persons, *query_plan.aliases],
            metadata_list(metadata, "relation_persons"),
            metadata_list(metadata, "chapter_persons"),
        )
        return max(base, min(1.0, 0.75 * base + 0.25 * relation_entity_bonus))
    return base


def _summary_score(query_keywords: list[str], query_grams: set[str], metadata: dict) -> float:
    summary = str(metadata.get("chapter_summary", ""))
    if not summary:
        return 0.0
    return _lexical_score(query_keywords, query_grams, summary)


def _position_score(query_plan: QueryPlan, metadata: dict) -> float:
    modes = set(query_plan.query_modes)
    if "first_appearance" not in modes and "chapter_locator" not in modes:
        return 0.0
    chapter_index = metadata.get("chapter_index")
    chunk_index = metadata.get("chunk_index")
    try:
        chapter_value = max(0, int(chapter_index))
    except Exception:
        chapter_value = 999
    try:
        chunk_value = max(0, int(chunk_index))
    except Exception:
        chunk_value = 999
    return 1.0 / (1.0 + chapter_value + chunk_value / 10.0)


def _relation_score(
    query_plan: QueryPlan,
    metadata: dict,
    relation_index: dict[str, dict[str, object]],
    text: str = "",
) -> float:
    if not query_plan.persons:
        return 0.0

    chunk_id = metadata.get("chunk_id")
    query_persons = {normalize_for_lexical(person) for person in query_plan.persons if person}
    if not query_persons:
        return 0.0

    relation_payload = relation_index.get(str(chunk_id)) if chunk_id else None
    relation_persons = {
        normalize_for_lexical(person)
        for person in (relation_payload or {}).get("persons", [])
        if person
    }
    matched_persons = query_persons & relation_persons
    matched_ratio = len(matched_persons) / len(query_persons)
    max_confidence = float((relation_payload or {}).get("max_confidence", 0.0) or 0.0)
    relation_types = {str(value) for value in (relation_payload or {}).get("relation_types", []) if value}
    type_hint_score = _relation_type_hint_score(query_plan, relation_types)
    relation_query = is_relation_query(query_plan)
    intent_types = relation_intent_types(query_plan)
    type_alignment = _relation_type_alignment(relation_types, intent_types)

    chapter_persons = {
        normalize_for_lexical(person)
        for person in metadata_list(metadata, "chapter_persons")
        if person
    }
    chapter_overlap = len(query_persons & chapter_persons) / len(query_persons) if chapter_persons else 0.0

    if len(query_persons) >= 2:
        if not relation_query:
            return min(0.22, 0.18 * chapter_overlap)
        if len(matched_persons) >= 2:
            base = 0.58 + 0.18 * type_hint_score + 0.14 * type_alignment
        else:
            base = _implicit_relation_score(query_plan, metadata, text)
    else:
        if not relation_query:
            return min(0.16, 0.14 * chapter_overlap)
        if relation_persons:
            base = 0.18 * matched_ratio
            if type_hint_score > 0:
                base += 0.18 * type_hint_score
            if type_alignment > 0:
                base += 0.16 * type_alignment
        else:
            alias_overlap = _overlap_ratio(query_plan.aliases, metadata_list(metadata, "aliases"), metadata_list(metadata, "chapter_aliases"))
            base = 0.10 * chapter_overlap + 0.06 * alias_overlap

    score = 0.7 * base + 0.3 * max_confidence
    return max(0.0, min(1.0, score))


def _relation_type_hint_score(query_plan: QueryPlan, relation_types: set[str]) -> float:
    if not relation_types:
        return 0.0

    normalized_query = normalize_for_lexical(query_plan.original_query)
    if not normalized_query:
        return 0.0

    from .config import RELATION_TYPE_HINTS

    matched = 0
    for relation_type in relation_types:
        for hint in RELATION_TYPE_HINTS.get(relation_type, set()):
            if normalize_for_lexical(hint) in normalized_query:
                matched += 1
                break

    if not matched:
        return 0.0
    return matched / len(relation_types)


def _relation_type_alignment(relation_types: set[str], intent_types: set[str]) -> float:
    if not relation_types or not intent_types:
        return 0.0
    overlap = relation_types & intent_types
    if not overlap:
        return 0.0
    return len(overlap) / len(intent_types)


def _implicit_relation_score(query_plan: QueryPlan, metadata: dict, text: str) -> float:
    if len(query_plan.persons) < 2 or not is_relation_query(query_plan):
        return 0.0

    entity_haystack = {
        normalize_for_lexical(value)
        for value in [
            *metadata_list(metadata, "persons"),
            *metadata_list(metadata, "aliases"),
        ]
        if value
    }
    query_persons = [normalize_for_lexical(person) for person in query_plan.persons if person]
    if not query_persons or not all(person in entity_haystack for person in query_persons):
        return 0.0

    normalized_text = normalize_for_lexical(text)
    normalized_query = normalize_for_lexical(query_plan.original_query)
    if not normalized_text or not all(person in normalized_text for person in query_persons):
        return 0.0
    if not _persons_are_close_in_text(normalized_text, query_persons, max_gap=120):
        return 0.0

    from .config import RELATION_INTENT_PATTERNS, RELATION_QUERY_HINTS

    intent_types = relation_intent_types(query_plan)
    score = 0.22
    if any(normalize_for_lexical(hint) in normalized_text for hint in RELATION_QUERY_HINTS):
        score += 0.12

    matched_intents = 0
    for relation_type in intent_types:
        if any(normalize_for_lexical(hint) in normalized_text for hint in RELATION_INTENT_PATTERNS.get(relation_type, ())):
            matched_intents += 1
    if intent_types:
        score += 0.14 * (matched_intents / len(intent_types))

    if normalized_query and normalized_text:
        overlap = len(char_grams(normalized_query, n=2) & char_grams(normalized_text[:1200], n=2))
        if overlap > 0:
            score += 0.05

    return max(0.0, min(0.45, score))


def _persons_are_close_in_text(text: str, persons: list[str], max_gap: int) -> bool:
    if len(persons) < 2:
        return False

    positions: list[tuple[int, int]] = []
    for person in persons:
        idx = text.find(person)
        if idx < 0:
            return False
        positions.append((idx, idx + len(person)))

    positions.sort()
    left_end = positions[0][1]
    right_start = positions[-1][0]
    return max(0, right_start - left_end) <= max_gap


def _overlap_ratio(left: list[str], primary: list[str], secondary: list[str]) -> float:
    if not left:
        return 0.0

    haystack = {normalize_for_lexical(value) for value in [*primary, *secondary] if value}
    if not haystack:
        return 0.0

    matches = 0
    for value in left:
        normalized = normalize_for_lexical(value)
        if normalized and normalized in haystack:
            matches += 1
    return matches / len(left)


def _prioritize_keyword_hits(
    ranked: list[RankedChunk],
    query_plan: QueryPlan,
    *,
    preserve_direct_event: bool = False,
) -> list[RankedChunk]:
    if not query_plan.keywords:
        return ranked

    hits = []
    misses = []
    for item in ranked:
        metadata = restore_runtime_metadata(item.document.metadata or {})
        metadata["hit_keywords"] = _hit_keywords(item.document.page_content, query_plan.keywords)
        metadata["hit_entities"] = _hit_entities(query_plan, metadata)
        item.document = item.document.model_copy(update={"metadata": metadata})
        if metadata["hit_keywords"] or metadata["hit_entities"]:
            hits.append(item)
        else:
            misses.append(item)

    if not hits:
        return ranked

    def hit_sort_key(item: RankedChunk) -> tuple[float, int, int, float]:
        metadata = item.document.metadata
        direct_event = float(metadata.get("direct_event_score", 0.0) or 0.0)
        return (
            direct_event if preserve_direct_event else 0.0,
            len(metadata.get("hit_entities", [])),
            len(metadata.get("hit_keywords", [])),
            item.ranking_score,
        )

    hits.sort(
        key=hit_sort_key,
        reverse=True,
    )
    return hits + misses


def _hit_entities(query_plan: QueryPlan, metadata: dict) -> list[str]:
    haystack = set()
    for key in ("persons", "locations", "events", "objects", "aliases"):
        haystack.update(metadata_list(metadata, key))
        haystack.update(metadata_list(metadata, f"chapter_{key}"))

    entities = [*query_plan.persons, *query_plan.locations, *query_plan.events, *query_plan.objects, *query_plan.aliases]
    return [entity for entity in entities if entity in haystack]


def _select_diverse(ranked: list[RankedChunk], top_k: int) -> list[RankedChunk]:
    selected: list[RankedChunk] = []
    deferred: list[RankedChunk] = []

    for item in ranked:
        if len(selected) >= top_k:
            break
        if any(too_similar(item.document.page_content, chosen.document.page_content) for chosen in selected):
            deferred.append(item)
            continue
        selected.append(item)

    if len(selected) < top_k:
        for item in deferred:
            if len(selected) >= top_k:
                break
            selected.append(item)
    return selected


def _lexical_score(query_keywords: list[str], query_grams: set[str], text: str) -> float:
    keyword_score = 0.0
    if query_keywords:
        keyword_score = sum(1 for keyword in query_keywords if keyword in text) / len(query_keywords)

    t_grams = char_grams(normalize_for_lexical(text[:2500]), n=2)
    overlap_score = 0.0
    if query_grams and t_grams:
        overlap_score = len(query_grams & t_grams) / len(query_grams)

    return max(0.0, min(1.0, 0.65 * keyword_score + 0.35 * overlap_score))


def _volume_score(query_plan: QueryPlan, metadata: dict) -> float:
    target_index = query_plan.target_volume_index
    if target_index is None:
        return 0.0
    try:
        candidate_index = int(metadata.get("volume_index"))
    except Exception:
        return 0.0

    if candidate_index == target_index:
        return 1.0
    if candidate_index < target_index:
        distance = target_index - candidate_index
        if distance == 1:
            return 0.58
        if distance == 2:
            return 0.34
        if distance == 3:
            return 0.18
        return 0.04
    distance = candidate_index - target_index
    if distance == 1:
        return 0.10
    return 0.0


def _placeholder_penalty(query_plan: QueryPlan, metadata: dict, text: str) -> float:
    normalized_query = normalize_for_lexical(query_plan.original_query)
    if any(term in normalized_query for term in ("插图", "彩页", "封面", "扉页", "设定图")):
        return 0.0

    chapter = str(metadata.get("chapter", ""))
    preview = re.sub(r"\s+", "", text[:160])
    chapter_compact = re.sub(r"\s+", "", chapter)
    placeholder_like = bool(metadata.get("is_placeholder_chunk"))
    placeholder_like = placeholder_like or any(term in chapter_compact for term in ("插图", "彩页", "封面", "扉页"))
    placeholder_like = placeholder_like or any(term in preview for term in ("卷首插图", "卷末插图", "人物设定图", "彩页"))
    if not placeholder_like:
        return 0.0

    entity_count = sum(
        len(metadata_list(metadata, key))
        for key in ("persons", "locations", "events", "objects", "aliases")
    )
    if entity_count > 0:
        return 0.10
    return 0.28


def _character_list_bonus(query_plan: QueryPlan, metadata: dict, text: str) -> float:
    if "character_list" not in set(query_plan.query_modes):
        return 0.0
    if metadata.get("is_synthetic_role_index"):
        role_score = _role_metadata_score(query_plan, metadata)
        return min(0.30, 0.18 + 0.10 * role_score)
    persons = metadata_list(metadata, "persons")
    chapter_persons = metadata_list(metadata, "chapter_persons")
    combined = {normalize_for_lexical(value) for value in [*persons, *chapter_persons] if value}
    if not combined:
        return -0.08

    role_score = _role_metadata_score(query_plan, metadata)
    text_hits = 0
    for role in query_plan.target_roles:
        for cue in _role_cues(role):
            if cue in text:
                text_hits += 1
                break
    base = min(0.18, 0.03 * len(combined))
    return min(0.24, base + 0.08 * role_score + 0.03 * text_hits)


def _role_metadata_score(query_plan: QueryPlan, metadata: dict) -> float:
    if not query_plan.target_roles:
        return 0.0
    text_fields = [
        str(metadata.get("chapter", "")),
        " ".join(metadata_list(metadata, "keywords")),
        " ".join(metadata_list(metadata, "chapter_keywords")),
        " ".join(metadata_list(metadata, "female_characters")),
        " ".join(metadata_list(metadata, "male_characters")),
    ]
    joined = " ".join(text_fields)
    matches = 0
    for role in query_plan.target_roles:
        if any(cue in joined for cue in _role_cues(role)):
            matches += 1
    return matches / len(query_plan.target_roles) if query_plan.target_roles else 0.0


def _role_cues(role: str) -> tuple[str, ...]:
    mapping = {
        "女主角": ("女主角", "女主", "女主人公"),
        "男主角": ("男主角", "男主", "男主人公"),
        "主角": ("主角", "主人公"),
        "主要角色": ("主要角色", "主要人物", "核心角色"),
        "角色": ("角色", "人物", "登场人物"),
    }
    return mapping.get(role, (role,))


def _merge_candidates(
    candidates: dict[str, tuple[Document, float | None]],
    docs_and_scores: list[tuple[Document, float]],
    *,
    source: str,
) -> None:
    for doc, distance in docs_and_scores:
        doc = _with_retrieval_source(doc, source)
        key = document_key(doc)
        current = candidates.get(key)
        if current is None:
            candidates[key] = (doc, distance)
            continue

        current_doc, current_distance = current
        merged_sources = _merge_retrieval_sources(current_doc, doc)
        if distance is not None and (current_distance is None or distance < current_distance):
            doc.metadata["retrieval_sources"] = merged_sources
            candidates[key] = (doc, distance)
        else:
            current_doc.metadata["retrieval_sources"] = merged_sources


def _with_retrieval_source(doc: Document, source: str) -> Document:
    metadata = dict(doc.metadata or {})
    sources = metadata_list(metadata, "retrieval_sources")
    if source and source not in sources:
        sources.append(source)
    metadata["retrieval_sources"] = sources
    return doc.model_copy(update={"metadata": metadata})


def _merge_retrieval_sources(*docs: Document) -> list[str]:
    ordered_sources = ("dense", "keyword", "keyword_combo", "volume")
    found = {
        source
        for doc in docs
        for source in metadata_list(doc.metadata or {}, "retrieval_sources")
    }
    return [source for source in ordered_sources if source in found]


def _expand_with_adjacent_chunks(
    db: Chroma,
    ranked: list[RankedChunk],
    *,
    query: str,
    top_k: int,
    model: str | None = None,
    search_scope: dict | None = None,
) -> list[RankedChunk]:
    if not ranked:
        return ranked

    anchor_count = min(3, len(ranked))
    anchor_items = ranked[:anchor_count]
    # Neighbor expansion is deterministic. The former LLM judge only decided
    # whether to fetch the previous/next chunk, adding an extra request without
    # changing the retrieval ranking. Keep the top three anchors and fetch both
    # adjacent chunks locally; the final answering model can judge their value.
    logger.info(
        f"Context expansion using local adjacency: anchors={anchor_count}, "
        "directions=prev,next."
    )
    expansion_requests: dict[str, dict[str, str]] = {}
    neighbor_ids: list[str] = []
    ranked_chunk_ids = {
        str(restore_runtime_metadata(item.document.metadata or {}).get("chunk_id", "")).strip()
        for item in ranked
    }
    claimed_neighbor_ids: set[str] = set()
    skipped_duplicate_neighbors = 0

    for item in anchor_items:
        metadata = restore_runtime_metadata(item.document.metadata or {})
        chunk_id = str(metadata.get("chunk_id", "")).strip()
        if not chunk_id:
            continue
        prev_neighbor = str(metadata.get("prev_chunk_id") or "").strip()
        next_neighbor = str(metadata.get("next_chunk_id") or "").strip()
        request = expansion_requests.setdefault(chunk_id, {})
        if prev_neighbor:
            if prev_neighbor in ranked_chunk_ids or prev_neighbor in claimed_neighbor_ids:
                skipped_duplicate_neighbors += 1
            else:
                request["prev"] = prev_neighbor
                claimed_neighbor_ids.add(prev_neighbor)
                neighbor_ids.append(prev_neighbor)
        if next_neighbor:
            if next_neighbor in ranked_chunk_ids or next_neighbor in claimed_neighbor_ids:
                skipped_duplicate_neighbors += 1
            else:
                request["next"] = next_neighbor
                claimed_neighbor_ids.add(next_neighbor)
                neighbor_ids.append(next_neighbor)

    if skipped_duplicate_neighbors:
        logger.info(
            f"Context expansion skipped {skipped_duplicate_neighbors} duplicate neighbors already ranked "
            "or claimed by a higher-ranked anchor."
        )

    if not neighbor_ids:
        logger.info("Context expansion selected 0 neighbor chunks.")
        return ranked

    fetched = _fetch_chunks_by_ids(db, sorted(set(neighbor_ids)))
    if not fetched:
        logger.info(f"Context expansion selected {len(neighbor_ids)} neighbors but fetched 0 chunks.")
        return ranked
    logger.info(f"Context expansion fetched {len(fetched)} neighbor chunks.")

    fetched_by_id = {
        str(restore_runtime_metadata(doc.metadata or {}).get("chunk_id", "")).strip(): doc
        for doc in fetched if in_scope(doc.metadata, search_scope)
    }
    expanded_count = 0
    for item in ranked:
        metadata = restore_runtime_metadata(item.document.metadata or {})
        chunk_id = str(metadata.get("chunk_id", "")).strip()
        request = expansion_requests.get(chunk_id)
        if not request:
            continue
        prev_doc = fetched_by_id.get(request.get("prev", ""))
        next_doc = fetched_by_id.get(request.get("next", ""))
        merged_text = merge_adjacent_texts(
            prev_doc.page_content if prev_doc else "",
            item.document.page_content,
            next_doc.page_content if next_doc else "",
        )
        if not merged_text or merged_text.strip() == item.document.page_content.strip():
            continue
        metadata["expanded_context_text"] = merged_text
        parts = [(doc.metadata, doc.page_content) for doc in (prev_doc, item.document, next_doc) if doc is not None]
        metadata.update(verified_expansion_bounds(merged_text, parts))
        metadata["expanded_prev_chunk_id"] = request.get("prev", "") if prev_doc else ""
        metadata["expanded_next_chunk_id"] = request.get("next", "") if next_doc else ""
        metadata["expansion_reason"] = request.get("reason", "")
        metadata["has_expanded_context"] = True
        item.document = item.document.model_copy(update={"metadata": metadata})
        expanded_count += 1

    logger.info(f"Context expansion merged adjacent text into {expanded_count} primary chunks.")
    return ranked


def merge_adjacent_texts(prev_text: str = "", current_text: str = "", next_text: str = "") -> str:
    pieces = [str(prev_text or "").strip(), str(current_text or "").strip(), str(next_text or "").strip()]
    merged = ""
    for piece in pieces:
        if not piece:
            continue
        merged = append_without_overlap(merged, piece, min_overlap=20)
    return merged


def _fetch_chunks_by_ids(db: Chroma, chunk_ids: list[str]) -> list[Document]:
    cleaned = [chunk_id for chunk_id in chunk_ids if str(chunk_id).strip()]
    if not cleaned:
        return []
    try:
        payload = ChromaRepository(db).get(ids=cleaned, include=["documents", "metadatas"])
    except Exception:
        return []

    ids = payload.get("ids", []) if isinstance(payload, dict) else []
    documents = payload.get("documents", []) if isinstance(payload, dict) else []
    metadatas = payload.get("metadatas", []) if isinstance(payload, dict) else []
    results: list[Document] = []
    for chunk_id, text, metadata in zip(ids, documents, metadatas, strict=False):
        if not text:
            continue
        doc = Document(page_content=text, metadata=metadata or {}, id=chunk_id)
        results.append(doc)
    return results


def _hit_keywords(text: str, keywords: list[str]) -> list[str]:
    return [keyword for keyword in keywords if keyword and keyword in text]


def _collection_count(db: Chroma) -> int:
    try:
        return int(ChromaRepository(db).count())
    except Exception:
        return 0


def _corpus_filter(corpus_names: list[str]) -> dict | None:
    cleaned = [name.strip() for name in corpus_names if str(name).strip()]
    if not cleaned:
        return None
    if len(cleaned) == 1:
        return {"corpus_name": cleaned[0]}
    return {"$or": [{"corpus_name": name} for name in cleaned]}


def _search_scope_filter(search_scope: dict | None) -> dict | None:
    if not isinstance(search_scope, dict):
        return None
    corpora = [str(name).strip() for name in search_scope.get("corpora", []) or [] if str(name).strip()]
    volumes_by_corpus = search_scope.get("volumes", {}) or {}
    if not corpora:
        return None

    clauses = []
    for corpus_name in corpora:
        corpus_clause = {"corpus_name": corpus_name}
        raw_volumes = volumes_by_corpus.get(corpus_name, []) if isinstance(volumes_by_corpus, dict) else []
        volume_indices = []
        for value in raw_volumes or []:
            try:
                volume_indices.append(int(value))
            except Exception:
                continue
        volume_indices = sorted(set(volume_indices))
        if volume_indices:
            volume_clause = _or_filter([{"volume_index": index} for index in volume_indices])
            clauses.append(_and_filter([corpus_clause, volume_clause]))
        else:
            clauses.append(corpus_clause)

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$or": clauses}


def _scope_corpus_names(search_scope: dict | None) -> list[str]:
    if not isinstance(search_scope, dict):
        return []
    return [str(name).strip() for name in search_scope.get("corpora", []) or [] if str(name).strip()]


def _has_manual_volume_filter(search_scope: dict | None) -> bool:
    if not isinstance(search_scope, dict):
        return False
    volumes = search_scope.get("volumes", {})
    if not isinstance(volumes, dict):
        return False
    return any(values for values in volumes.values())


def _target_volume_filter(query_plan: QueryPlan, base_filter: dict | None) -> dict | None:
    target_index = query_plan.target_volume_index
    if target_index is None:
        return None

    volume_clause = {"volume_index": target_index}
    if not base_filter:
        return volume_clause
    return _and_filter([base_filter, volume_clause])


def _or_filter(clauses: list[dict]) -> dict:
    cleaned = [clause for clause in clauses if clause]
    if not cleaned:
        return {}
    if len(cleaned) == 1:
        return cleaned[0]
    return {"$or": cleaned}


def _and_filter(clauses: list[dict]) -> dict:
    cleaned = [clause for clause in clauses if clause]
    if not cleaned:
        return {}
    if len(cleaned) == 1:
        return cleaned[0]
    return {"$and": cleaned}


def _filtered_keyword_search(
    db: Chroma,
    query_embedding: list[float],
    keyword: str,
    k: int,
    metadata_filter: dict,
) -> list[tuple[Document, float]]:
    return similarity_search_with_score_by_embedding(
        db,
        query_embedding,
        k=k,
        filter=metadata_filter or None,
        where_document={"$contains": keyword},
    )


def _filtered_multi_keyword_search(
    db: Chroma,
    query_embedding: list[float],
    keywords: list[str],
    k: int,
    metadata_filter: dict,
) -> list[tuple[Document, float]]:
    clauses = [{"$contains": keyword} for keyword in keywords if keyword]
    if len(clauses) < 2:
        return []
    return similarity_search_with_score_by_embedding(
        db,
        query_embedding,
        k=k,
        filter=metadata_filter or None,
        where_document={"$and": clauses},
    )


def _exact_multi_keyword_search(
    db: Chroma,
    keywords: list[str],
    metadata_filter: dict,
    *,
    limit: int,
) -> list[tuple[Document, float | None]]:
    """Fetch up to limit exact co-occurrences independently of vector similarity."""
    clauses = [{"$contains": keyword} for keyword in keywords if keyword]
    if len(clauses) < 2:
        return []
    try:
        payload = ChromaRepository(db).get(
            where=metadata_filter or None,
            where_document={"$and": clauses},
            include=["documents", "metadatas"],
            limit=limit,
        )
    except Exception:
        return []

    ids = payload.get("ids", []) if isinstance(payload, dict) else []
    documents = payload.get("documents", []) if isinstance(payload, dict) else []
    metadatas = payload.get("metadatas", []) if isinstance(payload, dict) else []
    return [
        (Document(page_content=text, metadata=metadata or {}, id=chunk_id), None)
        for chunk_id, text, metadata in zip(ids, documents, metadatas, strict=False)
        if text
    ]


def _lexical_anchor_terms(query_plan: QueryPlan) -> list[str]:
    """Return entity and possessive-object terms suitable for exact co-occurrence."""
    terms: list[str] = []
    seen: set[str] = set()

    def add(value: str) -> None:
        cleaned = str(value or "").strip()
        if not cleaned or cleaned in seen:
            return
        seen.add(cleaned)
        terms.append(cleaned)

    for person in [*query_plan.persons, *query_plan.aliases]:
        add(person)

    compact_query = re.sub(r"\s+", "", query_plan.original_query)
    for person in query_plan.persons:
        marker = f"{person}的"
        if marker not in compact_query:
            continue
        remainder = compact_query.split(marker, 1)[1]
        object_term = re.split(
            r"(?:是什么|是何时|什么时候|何时|哪里|在哪|怎么|怎样|为什么|是否|吗|呢|叫|死|杀|出生|失踪|离开|出现)",
            remainder,
            maxsplit=1,
        )[0].strip("的了是")
        if object_term:
            add(object_term[:8])

    if len(terms) == 1:
        for marker in _event_signal_terms(query_plan):
            add(marker)
            break

    return terms[:4]


def _lexical_anchor_score(terms: list[str], text: str) -> float:
    if len(terms) < 2 or not text:
        return 0.0
    matched = sum(1 for term in terms if term in text)
    return matched / len(terms)


def _event_signal_terms(query_plan: QueryPlan) -> tuple[str, ...]:
    query = re.sub(r"\s+", "", query_plan.original_query)
    event_groups = (
        (
            ("死亡", "死", "杀", "处决", "遇害", "丧命"),
            (
                "死亡",
                "死了",
                "死于",
                "被杀",
                "杀死",
                "杀掉",
                "处决",
                "除掉",
                "非死不可",
                "遇害",
                "丧命",
                "遗体",
                "遗骸",
            ),
        ),
        (("出生", "生于", "诞生"), ("出生", "生于", "诞生")),
        (("失踪", "消失"), ("失踪", "消失", "下落不明")),
        (("离开", "离去"), ("离开", "离去", "出发", "启程")),
    )
    for query_markers, evidence_terms in event_groups:
        if any(marker in query for marker in query_markers):
            return evidence_terms
    return ()


def _event_signal_score(event_terms: tuple[str, ...], text: str) -> float:
    if not event_terms or not text:
        return 0.0
    return 1.0 if any(term in text for term in event_terms) else 0.0


def _direct_event_evidence_score(
    lexical_anchor_terms: list[str],
    event_terms: tuple[str, ...],
    text: str,
    *,
    max_gap: int = 90,
) -> float:
    """Score an event cue that is locally tied to a queried entity/object.

    A chapter can later say that somebody's wolf is already dead, but a query
    asking when it died needs the scene in which that wolf is actually being
    killed.  The exact multi-keyword route guarantees the entity and object
    occur in the chunk. This additional check binds a concrete event cue to
    the queried object, avoiding a boost for an unrelated death in the same
    passage.
    """
    if len(lexical_anchor_terms) < 2 or not event_terms or not text:
        return 0.0

    entity_positions = _term_positions(text, lexical_anchor_terms[0])
    object_terms = [anchor for anchor in lexical_anchor_terms[1:] if anchor]
    if not entity_positions or not object_terms:
        return 0.0

    # These cues have an interpretable object relation. Other query cues such
    # as ``杀死`` still help lexical recall, but cannot distinguish "the wolf
    # killed someone" from "someone killed the wolf" without a parser.
    direct_terms = {"死亡", "死于", "被杀", "处决", "除掉", "非死不可", "遇害", "丧命", "遗体", "遗骸"}
    best_score = 0.0
    for event_term in event_terms:
        if event_term not in direct_terms:
            continue
        for object_term in object_terms:
            if not _event_binds_to_object(text, object_term, event_term, max_gap=max_gap):
                continue
            event_positions = _term_positions(text, event_term)
            entity_gap = min(
                abs(event_position - entity_position)
                for event_position in event_positions
                for entity_position in entity_positions
            )
            # Both anchors in the immediate scene is strongest. The entity can
            # be farther away when the prose continues with pronouns.
            score = 0.92 if entity_gap <= max_gap * 2 else 0.72
            best_score = max(best_score, score)
    return best_score


def _term_positions(text: str, term: str) -> list[int]:
    positions: list[int] = []
    start = 0
    while True:
        position = text.find(term, start)
        if position < 0:
            return positions
        positions.append(position)
        start = position + max(1, len(term))


def _event_binds_to_object(text: str, object_term: str, event_term: str, *, max_gap: int) -> bool:
    escaped_object = re.escape(object_term)
    escaped_event = re.escape(event_term)
    short_gap = min(max_gap, 24)

    patterns = [
        # "狼被杀" / "处决这头狼": an explicit object relationship.
        rf"{escaped_object}.{{0,{short_gap}}}?(?:被|遭|让|给).{{0,8}}?{escaped_event}",
        rf"{escaped_event}.{{0,{short_gap}}}?(?:这|那|小|冰原|头|只)*{escaped_object}",
        # "冰原狼...假如不除掉": the object is carried by the conditional
        # phrase rather than repeated after the verb.
        rf"{escaped_object}.{{0,{short_gap}}}?(?:假如不|若不|必须|应该|非得|需要).{{0,4}}?{escaped_event}",
    ]
    if event_term in {"遗体", "遗骸"}:
        # Remains are strong completion evidence in a contiguous scene.
        patterns.append(rf"{escaped_object}.{{0,{max_gap}}}?{escaped_event}")
    if event_term in {"死亡", "死于", "非死不可", "遇害", "丧命"}:
        patterns.append(rf"{escaped_object}.{{0,{short_gap}}}?{escaped_event}")
    return any(re.search(pattern, text) for pattern in patterns)


def _temporal_evidence_bonus(
    query_plan: QueryPlan,
    metadata: dict,
    lexical_anchor_score: float,
    event_signal_score: float,
) -> float:
    question = re.sub(r"\s+", "", query_plan.original_query)
    if not any(marker in question for marker in ("什么时候", "何时", "哪天", "何日", "几时", "何年")):
        return 0.0
    if lexical_anchor_score < 1.0 or event_signal_score <= 0:
        return 0.0
    try:
        chapter_index = max(0, int(metadata.get("chapter_index")))
    except (TypeError, ValueError):
        return 0.0
    return 0.14 / (1.0 + chapter_index / 20.0)
