from __future__ import annotations

from retrieval.query import _filter_locator_keywords, _is_locator_request_only, load_known_person_names
from retrieval import ranking


def test_filter_locator_keywords_keeps_short_known_entities() -> None:
    filtered = _filter_locator_keywords(
        ["月之桥", "星钥", "碎词", "第几章"],
        known_entities=["月之桥", "星钥"],
    )

    assert "月之桥" in filtered
    assert "星钥" in filtered
    assert "碎词" not in filtered
    assert "第几章" not in filtered


def test_filter_locator_keywords_keeps_short_terms_containing_known_entity() -> None:
    filtered = _filter_locator_keywords(
        ["校舍门", "坐摩", "场景"],
        known_entities=["校舍"],
    )

    assert "校舍门" in filtered
    assert "坐摩" not in filtered
    assert "场景" not in filtered


def test_locator_request_only_uses_known_entities_instead_of_fixed_names() -> None:
    assert _is_locator_request_only("小说中第几章", known_entities=[])
    assert not _is_locator_request_only("角色甲在小说中第几章", known_entities=["角色甲"])


def test_known_person_names_use_selected_corpus_artifacts(tmp_path, monkeypatch) -> None:
    import retrieval.query as query

    corpus_name = "冰与火"
    chunks_path = tmp_path / "corpora" / "冰与火" / "chunks.jsonl"
    chunks_path.parent.mkdir(parents=True)
    chunks_path.write_text(
        '{"metadata": {"persons": ["珊莎"]}}\n' * 3,
        encoding="utf-8",
    )
    monkeypatch.setattr(query, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(query, "CHUNKS_PATH", tmp_path / "legacy-chunks.jsonl")

    assert load_known_person_names([corpus_name]) == ["珊莎"]


def test_lexical_anchor_terms_extract_possessive_fact_terms() -> None:
    plan = ranking.QueryPlan(
        original_query="珊莎的狼是什么时候死的",
        core_question="珊莎的狼是什么时候死的",
        retrieval_focus="珊莎的狼是什么时候死的",
        premise_claims=[],
        retrieval_query="珊莎的狼是什么时候死的",
        keywords=["珊莎"],
        persons=["珊莎"],
        locations=[],
        events=["死亡"],
        objects=[],
        aliases=[],
        query_modes=("fact",),
        relation_intents=(),
        target_roles=[],
        target_volume=None,
        target_volume_index=None,
    )

    assert ranking._lexical_anchor_terms(plan) == ["珊莎", "狼"]
    assert ranking._event_signal_terms(plan) == (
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
    )


def test_direct_event_evidence_requires_a_concrete_event_near_an_anchor() -> None:
    direct_scene = "珊莎看着冰原狼。假如不除掉这头狼，她会伤心。"
    unrelated_death = "珊莎带着狼去散步。" + ("旁白" * 200) + "一个陌生人死了。"
    wrong_object = "珊莎带着狼散步，途中杀死了一只狮子。"
    terms = ("死亡", "死了", "杀死", "除掉", "遗体")

    assert ranking._direct_event_evidence_score(["珊莎", "狼"], terms, direct_scene) > 0.0
    assert ranking._direct_event_evidence_score(["珊莎", "狼"], terms, unrelated_death) == 0.0
    assert ranking._direct_event_evidence_score(["珊莎", "狼"], terms, wrong_object) == 0.0


def test_keyword_priority_preserves_direct_event_before_broader_entity_hits() -> None:
    from langchain_core.documents import Document
    from retrieval.models import RankedChunk

    def chunk(*, direct_event_score: float, hit_entities: list[str], ranking_score: float) -> RankedChunk:
        return RankedChunk(
            document=Document(
                page_content="珊莎相关正文",
                metadata={
                    "direct_event_score": direct_event_score,
                    "persons": hit_entities,
                    "hit_keywords": ["珊莎"],
                },
            ),
            distance=0.1,
            dense_score=0.0,
            lexical_score=0.0,
            metadata_score=0.0,
            summary_score=0.0,
            relation_score=0.0,
            position_score=0.0,
            score=1.0,
            ranking_score=ranking_score,
        )

    direct = chunk(direct_event_score=0.92, hit_entities=["珊莎"], ranking_score=1.5)
    broad = chunk(direct_event_score=0.0, hit_entities=["珊莎", "狼"], ranking_score=1.8)
    plan = ranking.QueryPlan(
        original_query="珊莎的狼是什么时候死的",
        core_question="珊莎的狼是什么时候死的",
        retrieval_focus="珊莎的狼",
        premise_claims=[],
        retrieval_query="珊莎的狼是什么时候死的",
        keywords=["珊莎"],
        persons=["珊莎"],
        locations=[],
        events=[],
        objects=[],
        aliases=[],
        query_modes=(),
        relation_intents=(),
        target_roles=[],
        target_volume=None,
        target_volume_index=None,
    )

    assert ranking._prioritize_keyword_hits([broad, direct], plan, preserve_direct_event=True) == [direct, broad]


def test_multi_keyword_search_requires_every_anchor(monkeypatch) -> None:
    calls: list[dict] = []

    def fake_search(_db, _embedding, *, k, filter=None, where_document=None):
        calls.append({"k": k, "filter": filter, "where_document": where_document})
        return []

    monkeypatch.setattr(ranking, "similarity_search_with_score_by_embedding", fake_search)

    result = ranking._filtered_multi_keyword_search(
        object(),
        [0.1],
        ["珊莎", "狼"],
        24,
        {"corpus_name": "冰与火之歌"},
    )

    assert result == []
    assert calls == [
        {
            "k": 24,
            "filter": {"corpus_name": "冰与火之歌"},
            "where_document": {
                "$and": [
                    {"$contains": "珊莎"},
                    {"$contains": "狼"},
                ]
            },
        }
    ]
