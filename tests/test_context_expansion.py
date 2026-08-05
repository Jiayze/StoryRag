from __future__ import annotations

from langchain_core.documents import Document

from retrieval.ranking import merge_adjacent_texts
from retrieval.models import RankedChunk
from retrieval import ranking


def test_merge_adjacent_texts_handles_missing_neighbors() -> None:
    assert merge_adjacent_texts("", "middle", "") == "middle"
    assert merge_adjacent_texts("before", "", "after") == "before\nafter"


def test_merge_adjacent_texts_appends_without_overlap() -> None:
    overlap = "shared bridge segment"
    prev_text = "A" * 25 + overlap
    current_text = overlap + "B" * 25

    assert merge_adjacent_texts(prev_text, current_text, "") == "A" * 25 + overlap + "B" * 25


def test_merge_adjacent_texts_adds_newlines_when_no_overlap() -> None:
    assert merge_adjacent_texts("alpha", "beta", "gamma") == "alpha\nbeta\ngamma"


def test_adjacent_expansion_uses_top_three_anchors_without_llm_judge(monkeypatch) -> None:
    def ranked_chunk(chunk_id: str, previous: str = "", following: str = "") -> RankedChunk:
        return RankedChunk(
            document=Document(
                page_content=f"current-{chunk_id}",
                metadata={
                    "chunk_id": chunk_id,
                    "prev_chunk_id": previous,
                    "next_chunk_id": following,
                },
            ),
            distance=0.1,
            dense_score=1.0,
            lexical_score=1.0,
            metadata_score=0.0,
            summary_score=0.0,
            relation_score=0.0,
            position_score=0.0,
            score=1.0,
        )

    anchors = [
        ranked_chunk("anchor-1", "prev-1", "next-1"),
        ranked_chunk("anchor-2", "prev-2", "next-2"),
        ranked_chunk("anchor-3", "prev-3", "next-3"),
        ranked_chunk("anchor-4", "prev-4", "next-4"),
    ]
    neighbors = [
        Document(page_content=chunk_id, metadata={"chunk_id": chunk_id})
        for chunk_id in ("prev-1", "next-1", "prev-2", "next-2", "prev-3", "next-3")
    ]
    fetched_ids: list[str] = []

    def fetch(_db, chunk_ids: list[str]) -> list[Document]:
        fetched_ids.extend(chunk_ids)
        return neighbors

    monkeypatch.setattr(ranking, "_fetch_chunks_by_ids", fetch)
    monkeypatch.setattr(
        "retrieval.context_expansion.decide_chunk_expansions",
        lambda **_: (_ for _ in ()).throw(AssertionError("LLM expansion judge must not be called")),
    )

    ranking._expand_with_adjacent_chunks(object(), anchors, query="question", top_k=6)

    assert set(fetched_ids) == {"prev-1", "next-1", "prev-2", "next-2", "prev-3", "next-3"}
    assert "prev-1" in anchors[0].document.metadata["expanded_context_text"]
    assert "next-3" in anchors[2].document.metadata["expanded_context_text"]
    assert "expanded_context_text" not in anchors[3].document.metadata


def test_adjacent_expansion_skips_neighbors_already_in_ranked_results(monkeypatch) -> None:
    first = RankedChunk(
        document=Document(
            page_content="current-first",
            metadata={"chunk_id": "first", "next_chunk_id": "second"},
        ),
        distance=0.1,
        dense_score=1.0,
        lexical_score=1.0,
        metadata_score=0.0,
        summary_score=0.0,
        relation_score=0.0,
        position_score=0.0,
        score=1.0,
    )
    second = RankedChunk(
        document=Document(
            page_content="current-second",
            metadata={"chunk_id": "second", "prev_chunk_id": "first", "next_chunk_id": "third"},
        ),
        distance=0.2,
        dense_score=0.9,
        lexical_score=0.9,
        metadata_score=0.0,
        summary_score=0.0,
        relation_score=0.0,
        position_score=0.0,
        score=0.9,
    )
    fetched_ids: list[str] = []

    def fetch(_db, chunk_ids: list[str]) -> list[Document]:
        fetched_ids.extend(chunk_ids)
        return [Document(page_content="current-third", metadata={"chunk_id": "third"})]

    monkeypatch.setattr(ranking, "_fetch_chunks_by_ids", fetch)
    ranking._expand_with_adjacent_chunks(object(), [first, second], query="question", top_k=6)

    assert fetched_ids == ["third"]
    assert "expanded_context_text" not in first.document.metadata
    assert second.document.metadata["expanded_context_text"] == "current-second\ncurrent-third"
