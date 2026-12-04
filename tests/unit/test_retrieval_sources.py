from __future__ import annotations

import pytest
from langchain_core.documents import Document

from desktop_app.window import _evidence_source_label
from qa.context import build_followup_context_options
from retrieval import ranking
from retrieval.models import QueryPlan


def _query_plan(*, target_volume_index: int | None = None, keywords: list[str] | None = None) -> QueryPlan:
    return QueryPlan(
        original_query="第3卷温水发生了什么",
        core_question="温水发生了什么",
        retrieval_focus="温水",
        premise_claims=[],
        retrieval_query="温水发生了什么",
        keywords=keywords or ["温水"],
        persons=[],
        locations=[],
        events=[],
        objects=[],
        aliases=[],
        query_modes=(),
        relation_intents=(),
        target_roles=[],
        target_volume="第3卷" if target_volume_index is not None else None,
        target_volume_index=target_volume_index,
    )


def test_keyword_search_combines_document_and_metadata_filters(monkeypatch) -> None:
    calls: list[dict] = []

    def fake_search(_db, _embedding, *, k, filter=None, where_document=None):
        calls.append({"k": k, "filter": filter, "where_document": where_document})
        return [(Document(page_content="温水出现在正文中", metadata={"chunk_id": "1"}), 0.25)]

    monkeypatch.setattr(ranking, "similarity_search_with_score_by_embedding", fake_search)

    result = ranking._filtered_keyword_search(
        object(),
        [0.1, 0.2],
        "温水",
        8,
        {"corpus_name": "book"},
    )

    assert result[0][0].page_content == "温水出现在正文中"
    assert result[0][1] == 0.25
    assert calls == [
        {
            "k": 8,
            "filter": {"corpus_name": "book"},
            "where_document": {"$contains": "温水"},
        }
    ]


def test_target_volume_filter_only_contains_explicit_target() -> None:
    volume_filter = ranking._target_volume_filter(_query_plan(target_volume_index=3), {"corpus_name": "book"})

    assert volume_filter == {
        "$and": [
            {"corpus_name": "book"},
            {"volume_index": 3},
        ]
    }


@pytest.mark.parametrize(("fetch_k", "expected_limit"), [(40, 120), (56, 168)])
def test_exact_recall_is_bounded_and_does_not_change_input_metadata(monkeypatch, fetch_k, expected_limit) -> None:
    calls = []
    raw_metadata = {"chunk_id": "shared", "persons": "温水 | 珊莎"}
    document = Document(page_content="温水和珊莎一起出现。", metadata=raw_metadata)

    class Database:
        class Collection:
            def count(self):
                return 1000

            def get(self, **kwargs):
                calls.append(kwargs)
                return {"ids": [], "documents": [], "metadatas": []}

        _collection = Collection()

    plan = _query_plan(keywords=["温水", "珊莎"])
    plan.persons = ["温水", "珊莎"]
    monkeypatch.setattr(ranking, "embed_query_once", lambda *_: [0.1])
    monkeypatch.setattr(ranking, "load_relation_index", lambda *_: {})
    monkeypatch.setattr(ranking, "similarity_search_with_score_by_embedding", lambda *_, **_kw: [(document, 0.1)])

    result = ranking.retrieve_context(
        Database(), plan.original_query, query_plan=plan, corpus_names=["book"], fetch_k=fetch_k,
        expand_neighbors=False, exact_keyword_first=True, min_hybrid_score=0.0,
    )

    assert calls == [{
        "where": {"corpus_name": "book"},
        "where_document": {"$and": [{"$contains": "温水"}, {"$contains": "珊莎"}]},
        "include": ["documents", "metadatas"],
        "limit": expected_limit,
    }]
    assert document.metadata == raw_metadata
    assert result.chunks[0].document.metadata["persons"] == ["温水", "珊莎"]
    assert result.chunks[0].document.metadata["retrieval_sources"] == ["dense", "keyword", "keyword_combo"]
    assert result.chunks[0].document.metadata["hit_keywords"] == ["温水", "珊莎"]


@pytest.mark.parametrize("fetch_k", [40, 56])
def test_retrieval_keeps_global_search_and_adds_target_volume_source(monkeypatch, fetch_k) -> None:
    score_calls: list[dict] = []

    def doc(chunk_id: str, volume_index: int, text: str) -> Document:
        return Document(
            page_content=text,
            metadata={
                "chunk_id": chunk_id,
                "source": "book.txt",
                "doc_name": "book.txt",
                "corpus_name": "book",
                "volume_index": volume_index,
                "chapter": f"第{volume_index}卷",
                "chunk_index": int(chunk_id),
            },
        )

    dense_doc = doc("1", 1, "其他卷内容")
    target_doc = doc("3", 3, "温水在目标卷内容")

    def fake_scored_search(_db, _embedding, *, k, filter=None, where_document=None):
        score_calls.append({"k": k, "filter": filter, "where_document": where_document})
        if where_document:
            return [(doc("3", 3, "温水在目标卷内容"), 0.15)]
        if filter is None:
            return [(dense_doc, 0.2), (target_doc, 0.3)]
        return [(doc("3", 3, "温水在目标卷内容"), 0.1)]

    class Collection:
        def count(self):
            return 100

    class Database:
        _collection = Collection()

    monkeypatch.setattr(ranking, "similarity_search_with_score_by_embedding", fake_scored_search)
    monkeypatch.setattr(ranking, "embed_query_once", lambda *_args: [0.1, 0.2])
    monkeypatch.setattr(ranking, "load_relation_index", lambda *_args, **_kwargs: {})

    result = ranking.retrieve_context(
        Database(),
        "第3卷温水发生了什么",
        query_plan=_query_plan(target_volume_index=3),
        top_k=3,
        fetch_k=fetch_k,
        expand_neighbors=False,
        exact_keyword_first=False,
        min_hybrid_score=0.0,
        rerank_enabled=False,
    )

    assert score_calls == [
        {"k": fetch_k, "filter": None, "where_document": None},
        {"k": 12, "filter": {"volume_index": 3}, "where_document": None},
        {
            "k": 8,
            "filter": None,
            "where_document": {"$contains": "温水"},
        }
    ]
    assert any(item.document.metadata["chunk_id"] == "1" for item in result.chunks)
    target = next(item for item in result.chunks if item.document.metadata["chunk_id"] == "3")
    assert target.document.metadata["retrieval_sources"] == ["dense", "keyword", "volume"]


def test_manual_volume_scope_does_not_trigger_automatic_volume_search(monkeypatch) -> None:
    score_calls: list[dict] = []

    class Collection:
        def count(self):
            return 20

    class Database:
        _collection = Collection()

    monkeypatch.setattr(ranking, "embed_query_once", lambda *_args: [0.1])
    monkeypatch.setattr(ranking, "load_relation_index", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(
        ranking,
        "similarity_search_with_score_by_embedding",
        lambda _db, _embedding, *, k, filter=None, where_document=None: score_calls.append(
            {"k": k, "filter": filter, "where_document": where_document}
        )
        or [],
    )

    ranking.retrieve_context(
        Database(),
        "第3卷温水发生了什么",
        search_scope={"corpora": ["book"], "volumes": {"book": [3]}},
        query_plan=_query_plan(target_volume_index=3),
        expand_neighbors=False,
    )

    assert score_calls == [
        {
            "k": 20,
            "filter": {"$and": [{"corpus_name": "book"}, {"volume_index": 3}]},
            "where_document": None,
        },
        {
            "k": 8,
            "filter": {"$and": [{"corpus_name": "book"}, {"volume_index": 3}]},
            "where_document": {"$contains": "温水"},
        },
    ]


def test_merged_evidence_preserves_retrieval_sources() -> None:
    def chunk(index: int, sources: list[str]) -> object:
        from retrieval.models import RankedChunk

        return RankedChunk(
            document=Document(
                page_content=f"正文{index}",
                metadata={
                    "chunk_id": str(index),
                    "source": "book.txt",
                    "doc_name": "book.txt",
                    "corpus_name": "book",
                    "chapter": "第一章",
                    "chunk_index": index,
                    "retrieval_sources": sources,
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

    options = build_followup_context_options([chunk(1, ["dense"]), chunk(2, ["keyword", "volume"])])

    assert len(options) == 1
    assert options[0]["retrieval_sources"] == ["dense", "keyword", "volume"]


def test_evidence_label_renders_merged_source_tags() -> None:
    label = _evidence_source_label(
        {
            "source": "book.txt",
            "chapter": "第一章",
            "chunk_index": "1",
            "score": 0.9,
            "context_role_label": "Primary Evidence",
            "retrieval_sources": ["dense", "keyword", "volume"],
        }
    )

    assert "召回方式：向量 + 关键词 + 分卷" in label
