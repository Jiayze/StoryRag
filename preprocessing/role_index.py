from __future__ import annotations

import re
from collections import Counter, defaultdict
from threading import Event

from core import raise_if_cancelled
from core.text import sha1_hex as _sha1_hex, stable_id as _stable_id

from .enrichment import DeepSeekEnricher, merge_keywords
from .schema import (
    ChunkArtifact,
    PreprocessingResult,
)


def rebuild_role_indexes(
    result: PreprocessingResult,
    *,
    enricher: DeepSeekEnricher | None = None,
    cancel_event: Event | None = None,
) -> None:
    """Regenerate each corpus's volume indexes and, when needed, its whole-corpus index."""
    original_chunks = [chunk for chunk in result.chunks if not chunk.metadata.get("is_synthetic_role_index")]
    by_corpus: dict[str, list[ChunkArtifact]] = defaultdict(list)
    for chunk in original_chunks:
        by_corpus[chunk.corpus_name].append(chunk)

    role_chunks: list[ChunkArtifact] = []
    for corpus, chunks in by_corpus.items():
        volumes: dict[tuple[int, str, str], list[ChunkArtifact]] = defaultdict(list)
        unscoped: list[ChunkArtifact] = []
        for chunk in chunks:
            volume = _volume_key(chunk)
            if volume is None:
                unscoped.append(chunk)
            else:
                volumes[volume].append(chunk)

        ordered_volumes = sorted(volumes.items())
        for _, volume_chunks in ordered_volumes:
            volume_chunks.sort(key=_source_order)
        next_index = max(chunk.chunk_index for chunk in chunks) + 1
        if len(ordered_volumes) != 1 or unscoped:
            ordered_chunks = [chunk for _, volume_chunks in ordered_volumes for chunk in volume_chunks]
            ordered_chunks.extend(sorted(unscoped, key=_source_order))
            raise_if_cancelled(cancel_event)
            whole = _build_single_role_index_chunk(corpus, ordered_chunks, chunk_index=next_index)
            if whole is not None:
                role_chunks.append(whole)
                next_index += 1

        for volume, volume_chunks in ordered_volumes:
            raise_if_cancelled(cancel_event)
            role = _build_single_role_index_chunk(
                corpus,
                volume_chunks,
                chunk_index=next_index,
                volume=volume,
                enricher=enricher,
            )
            if role is not None:
                role_chunks.append(role)
                next_index += 1

    result.chunks = [*original_chunks, *role_chunks]
    counts = Counter(chunk.doc_id for chunk in result.chunks)
    degraded = Counter(chunk.doc_id for chunk in result.chunks if chunk.metadata.get("llm_degraded"))
    for document in result.documents:
        document.chunk_count = counts[document.doc_id]
        document.metadata["llm_degraded_chunk_count"] = degraded[document.doc_id]


def _volume_key(chunk: ChunkArtifact) -> tuple[int, str, str] | None:
    label = str(chunk.metadata.get("volume_label") or "").strip()
    volume_id = str(chunk.metadata.get("volume_id") or "").strip()
    raw_index = chunk.metadata.get("volume_index")
    if not label or not volume_id or raw_index is None:
        return None
    try:
        index = int(raw_index)
    except (TypeError, ValueError):
        return None
    return index, volume_id, label


def _source_order(chunk: ChunkArtifact) -> tuple[str, int, str]:
    return str(chunk.metadata.get("relative_path") or chunk.source_path), chunk.chunk_index, chunk.chunk_id


def _build_single_role_index_chunk(
    corpus_name: str,
    source_chunks: list[ChunkArtifact],
    *,
    chunk_index: int,
    volume: tuple[int, str, str] | None = None,
    enricher: DeepSeekEnricher | None = None,
) -> ChunkArtifact | None:
    volume_index, volume_id, scope_label = volume or (0, "", "全文")
    source = source_chunks[0] if volume else None
    doc_id = source.doc_id if source else _stable_id("doc", corpus_name, "synthetic-role-index")
    chapter_id = _stable_id("chapter", doc_id, "synthetic", volume_id or scope_label, "角色总表")
    chapter_title = f"{scope_label}角色总表" if volume else "角色总表"
    person_counter: Counter[str] = Counter()
    relation_counter: Counter[str] = Counter()
    relation_type_counter: Counter[str] = Counter()
    keyword_counter: Counter[str] = Counter()

    evidence_parts: list[str] = []
    for chunk in source_chunks:
        for person in chunk.metadata.get("persons", []) or []:
            if person:
                person_counter[str(person)] += 1
        relations = chunk.metadata.get("relations") or chunk.metadata.get("important_relationships") or []
        for relation in relations:
            relation_text = str(relation)
            relation_counter[relation_text] += 1
            if ":" in relation_text:
                relation_type_counter[relation_text.split(":", 1)[-1]] += 1
        for keyword in chunk.keywords[:6]:
            if keyword:
                keyword_counter[str(keyword)] += 1
        if enricher and len(evidence_parts) < 18:
            evidence_snippet = re.sub(r"\s+", " ", chunk.text.strip())[:180]
            evidence_parts.append(f"[{chunk.chapter_title}] {evidence_snippet}")

    if not person_counter:
        return None

    fallback_major = [name for name, _ in person_counter.most_common(12)]
    fallback_relationships = [name for name, _ in relation_counter.most_common(10)]
    fallback_keywords = [name for name, _ in keyword_counter.most_common(14)]
    evidence_text = "\n".join(evidence_parts)

    role_summary = _build_role_index_summary(
        scope_label=scope_label,
        fallback_major=fallback_major,
        fallback_relationships=fallback_relationships,
    )
    female_candidates = _guess_gendered_characters(source_chunks, target="female")
    male_candidates = _guess_gendered_characters(source_chunks, target="male")
    llm_keywords: list[str] = []
    llm_major = fallback_major
    llm_relationships = fallback_relationships
    llm_summary = role_summary
    role_index_degraded = False

    if enricher:
        role_enrichment = enricher.enrich_role_index(
            title=chapter_title,
            scope_label=scope_label,
            evidence_text=evidence_text,
            fallback_major_characters=fallback_major,
            fallback_relationships=fallback_relationships,
            fallback_keywords=fallback_keywords,
        )
        if role_enrichment.used_llm:
            if role_enrichment.summary:
                llm_summary = role_enrichment.summary
            llm_major = role_enrichment.major_characters or fallback_major
            female_candidates = role_enrichment.female_characters or female_candidates
            male_candidates = role_enrichment.male_characters or male_candidates
            llm_relationships = role_enrichment.important_relationships or fallback_relationships
            llm_keywords = role_enrichment.keywords
        if role_enrichment.degraded:
            role_index_degraded = True

    text = _render_role_index_text(
        scope_label=scope_label,
        summary=llm_summary,
        major_characters=llm_major,
        female_characters=female_candidates,
        male_characters=male_candidates,
        relationships=llm_relationships,
    )
    chunk_keywords = merge_keywords(llm_keywords, fallback_keywords, llm_major, female_candidates, limit=18)
    relative_path = (
        str(source.metadata.get("relative_path") or source.source_path) if source else f"{corpus_name}/__role_index__"
    )
    chunk_metadata = {
        "persons": llm_major[:12],
        "chapter_persons": llm_major[:12],
        "locations": [],
        "events": [],
        "objects": [],
        "aliases": [],
        "keywords": chunk_keywords,
        "chapter_keywords": chunk_keywords,
        "chapter_locations": [],
        "chapter_events": [],
        "chapter_objects": [],
        "chapter_aliases": [],
        "relative_path": relative_path,
        "is_synthetic_role_index": True,
        "role_index_scope": scope_label,
        "female_characters": female_candidates[:10],
        "male_characters": male_candidates[:10],
        "important_relationships": llm_relationships[:12],
        "source_chunk_ids": [item.chunk_id for item in source_chunks[:24]],
        "role_relation_types": [name for name, _ in relation_type_counter.most_common(6)],
    }
    if volume:
        chunk_metadata["volume_label"] = scope_label
        chunk_metadata["volume_index"] = volume_index
        chunk_metadata["volume_id"] = volume_id
    if role_index_degraded:
        chunk_metadata["llm_degraded"] = True
        chunk_metadata["llm_degraded_scopes"] = ["role_index"]

    chunk_id = _stable_id(
        "chunk",
        doc_id,
        chapter_id,
        "role_index",
        scope_label,
        _sha1_hex(text),
    )
    return ChunkArtifact(
        chunk_id=chunk_id,
        doc_id=doc_id,
        chapter_id=chapter_id,
        source_path=source.source_path if source else relative_path,
        doc_name=source.doc_name if source else "角色总表",
        corpus_name=corpus_name,
        chapter_title=chapter_title,
        chapter_index=-1,
        chunk_index=chunk_index,
        char_start=0,
        char_end=0,
        text=text,
        summary=llm_summary,
        keywords=chunk_keywords,
        metadata=chunk_metadata,
    )


def _build_role_index_summary(
    *,
    scope_label: str,
    fallback_major: list[str],
    fallback_relationships: list[str],
) -> str:
    major_text = "、".join(fallback_major[:6]) if fallback_major else "暂无明确角色"
    relation_text = "；关系线索：" + "、".join(fallback_relationships[:4]) if fallback_relationships else ""
    return f"{scope_label}角色总表：主要人物包括{major_text}{relation_text}。"


def _guess_gendered_characters(source_chunks: list[ChunkArtifact], *, target: str) -> list[str]:
    known = Counter(
        str(person)
        for chunk in source_chunks
        for person in chunk.metadata.get(f"{target}_characters", []) or []
        if person
    )
    if known:
        return [name for name, _ in known.most_common(8)]
    cue = "她" if target == "female" else "他"
    counter: Counter[str] = Counter()
    for chunk in source_chunks:
        text = chunk.text
        if cue not in text:
            continue
        for person in chunk.metadata.get("persons", []) or []:
            if person and person in text:
                counter[str(person)] += text.count(cue)
    return [name for name, _ in counter.most_common(8)]


def _render_role_index_text(
    *,
    scope_label: str,
    summary: str,
    major_characters: list[str],
    female_characters: list[str],
    male_characters: list[str],
    relationships: list[str],
) -> str:
    sections = [
        f"【{scope_label}角色总表】",
        f"摘要：{summary}" if summary else "",
        f"主要角色：{'、'.join(major_characters) if major_characters else '暂无'}",
        f"女性角色：{'、'.join(female_characters) if female_characters else '暂无'}",
        f"男性角色：{'、'.join(male_characters) if male_characters else '暂无'}",
        f"重要关系：{'；'.join(relationships) if relationships else '暂无'}",
    ]
    return "\n".join(part for part in sections if part).strip()
