"""Build one evidence list per prompt while retaining each retrieval route's references."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from itertools import zip_longest

from retrieval import RankedChunk, metadata_list
from retrieval.formatting import ranked_evidence_text


def _key(item: RankedChunk) -> tuple[str, ...]:
    meta = item.document.metadata
    corpus = str(meta.get("corpus_name") or "")
    if chunk_id := str(meta.get("chunk_id") or "").strip():
        return corpus, chunk_id
    # Older indexes may lack IDs. Never collapse two passages just because their openings match.
    return (
        corpus,
        str(meta.get("doc_id") or meta.get("source") or meta.get("doc_name") or ""),
        str(meta.get("chapter_id") or meta.get("chapter") or ""),
        str(meta.get("chunk_index", "")),
        item.document.page_content.strip(),
    )


def _with_neighbors(first: RankedChunk, other: RankedChunk) -> RankedChunk:
    # Different routes may fetch the same anchor with different neighbors. Preserve both
    # sides without mutating either retrieval result or moving the anchor in the ranking.
    anchor = first.document.page_content.strip()
    original = ranked_evidence_text(first)
    extra = ranked_evidence_text(other)
    if not anchor or extra in original or anchor not in original or anchor not in extra:
        return first
    before, _, after = original.partition(anchor)
    more_before, _, more_after = extra.partition(anchor)
    meta = dict(first.document.metadata)
    if len(more_before) > len(before):
        before = more_before
        meta["expanded_prev_chunk_id"] = other.document.metadata.get("expanded_prev_chunk_id", "")
    if len(more_after) > len(after):
        after = more_after
        meta["expanded_next_chunk_id"] = other.document.metadata.get("expanded_next_chunk_id", "")
    meta["expanded_context_text"] = before + anchor + after
    meta["has_expanded_context"] = True
    if meta["expanded_context_text"] != original:
        meta.pop("expanded_char_start", None)
        meta.pop("expanded_char_end", None)
    return replace(first, document=first.document.model_copy(update={"metadata": meta}))


def unique_chunks(chunks: Iterable[RankedChunk]) -> list[RankedChunk]:
    by_key: dict[tuple[str, ...], RankedChunk] = {}
    for chunk in chunks:
        key = _key(chunk)
        by_key[key] = _with_neighbors(by_key[key], chunk) if key in by_key else chunk
    return list(by_key.values())


@dataclass
class PromptEvidence:
    pinned: list[RankedChunk]
    current: list[RankedChunk]
    references: dict[tuple[str, ...], str]

    def refs_for(self, chunks: list[RankedChunk]) -> list[str]:
        return list(dict.fromkeys(ref for item in chunks if (ref := self.references.get(_key(item)))))

    def texts(self) -> list[str]:
        return [ranked_evidence_text(chunk) for chunk in (*self.pinned, *self.current)]


def _overlapping_groups(items: list[RankedChunk]) -> list[tuple[RankedChunk, list[RankedChunk]]]:
    """Only join passages whose chapter, absolute bounds and shared characters agree."""
    sections: dict[tuple, list[tuple[int, int, int, RankedChunk]]] = {}
    aligned: list[tuple[int, RankedChunk, list[RankedChunk]]] = []
    for rank, item in enumerate(items):
        meta = item.document.metadata
        text = ranked_evidence_text(item)
        section = tuple(meta.get(key) for key in ("corpus_name", "doc_id", "chapter_id"))
        prefix = "expanded_" if meta.get("expanded_context_text") else ""
        start, end = meta.get(prefix + "char_start"), meta.get(prefix + "char_end")
        if (
            not all(section)
            or not meta.get("chunk_id")
            or meta.get("is_synthetic_role_index")
            or not isinstance(start, int)
            or not isinstance(end, int)
            or start < 0
            or end - start != len(text)
            or (not prefix and text != item.document.page_content)
        ):
            aligned.append((rank, item, [item]))
            continue
        sections.setdefault(section, []).append((start, end, rank, item))

    for rows in sections.values():
        rows.sort(key=lambda entry: entry[:3])
        while rows:
            start, end, best_rank, best = rows.pop(0)
            text = ranked_evidence_text(best)
            members = [best]
            while rows and rows[0][0] < end:
                left, right, rank, other = rows[0]
                incoming = ranked_evidence_text(other)
                shared = min(end, right) - left
                if text[left - start : left - start + shared] != incoming[:shared]:
                    break
                rows.pop(0)
                text += incoming[shared:]
                end = max(end, right)
                members.append(other)
                if rank < best_rank:
                    best_rank, best = rank, other
            if len(members) > 1:
                ids = list(
                    dict.fromkeys(
                        str(value)
                        for member in members
                        for field in ("expanded_prev_chunk_id", "chunk_id", "expanded_next_chunk_id")
                        if (value := member.document.metadata.get(field))
                    )
                )
                meta = {
                    **_anchor_only(best).document.metadata,
                    "char_start": start,
                    "char_end": end,
                    "merged_chunk_ids": ids,
                    "chunk_id": f"{ids[0]}..{ids[-1]}",
                    "context_merge_reason": "continuous_retrieval_chunks",
                }
                best = replace(best, document=best.document.model_copy(update={"page_content": text, "metadata": meta}))
            aligned.append((best_rank, best, members))
    return [(item, members) for _, item, members in sorted(aligned, key=lambda x: x[0])]


def _assemble(pinned: list[RankedChunk], retrieved: list[RankedChunk]) -> PromptEvidence:
    evidence = PromptEvidence(pinned=unique_chunks(pinned), current=[], references={})
    selected = {}
    for index, item in enumerate(evidence.pinned, 1):
        key = _key(item)
        selected[key] = index
        for member in metadata_list(item.document.metadata, "merged_chunk_ids"):
            selected.setdefault((key[0], member), index)

    remaining = []
    for item in unique_chunks(retrieved):
        key = _key(item)
        if index := selected.get(key):
            prior = evidence.pinned[index - 1]
            if _key(prior) == key:
                prior = evidence.pinned[index - 1] = _with_neighbors(prior, item)
            if ranked_evidence_text(item) in ranked_evidence_text(prior):
                evidence.references[key] = f"E{index}"
                continue
        remaining.append(item)
    for item, members in _overlapping_groups(remaining):
        evidence.current.append(item)
        for member in members:
            evidence.references[_key(member)] = f"E{len(evidence.pinned) + len(evidence.current)}"
    return evidence


class EvidenceBudgetError(ValueError):
    """A user pin or a route's primary match must not silently vanish."""


def _anchor_only(item: RankedChunk) -> RankedChunk:
    metadata = {
        key: value
        for key, value in item.document.metadata.items()
        if not key.startswith("expanded_") and key != "has_expanded_context"
    }
    return replace(item, document=item.document.model_copy(update={"metadata": metadata}))


def prepare_evidence(
    pinned: list[RankedChunk],
    retrieved: list[RankedChunk],
    *,
    routes: list[list[RankedChunk]] | None = None,
    char_budget: int = 0,
) -> PromptEvidence:
    """Count complete, deduplicated bodies only. Never truncate a quote or drop an entire route."""
    if char_budget < 0:
        raise EvidenceBudgetError("原文字符预算必须为非负数。")
    full = _assemble(pinned, retrieved)
    if not char_budget or sum(map(len, full.texts())) <= char_budget:
        return full

    routes = routes or [retrieved]
    # Reserve each route's best anchor (without optional neighbors) and all pins first.
    anchors = unique_chunks(route[0] for route in routes if route)
    selected = {_key(item): _anchor_only(item) for item in anchors}
    evidence = _assemble(pinned, list(selected.values()))
    if sum(map(len, evidence.texts())) > char_budget:
        raise EvidenceBudgetError(
            "固定片段与各路首条证据已超过原文预算，请减少固定片段或调高 RAG_EVIDENCE_CHAR_BUDGET。"
        )

    # Interleave ranks. Replacing one item can change overlaps, so price the final assembly.
    ordered = unique_chunks(item for level in zip_longest(*routes) for item in level if item is not None)
    for item in ordered:
        key = _key(item)
        candidates = [item]
        if key not in selected and item.document.metadata.get("expanded_context_text"):
            candidates.append(_anchor_only(item))
        for candidate in candidates:
            trial = {**selected, key: candidate}
            proposal = _assemble(pinned, list(trial.values()))
            if sum(map(len, proposal.texts())) <= char_budget:
                evidence, selected = proposal, trial
                break
    return evidence
