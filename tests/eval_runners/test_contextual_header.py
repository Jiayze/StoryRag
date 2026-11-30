"""富化头必须正确恢复 Chroma 元数据，并让向量缓存绑定实际编码输入。"""

from __future__ import annotations

from eval.runners.build_contextual_db import build_header, clean_list, relation_phrases, slice_digest


def test_persisted_entity_names_are_not_split_into_characters() -> None:
    assert clean_list("弗农·德思礼 | 德思礼太太 | 达力", 10) == ["弗农·德思礼", "德思礼太太", "达力"]
    header = build_header({"persons": "哈利·波特 | 赫敏", "locations": "霍格沃茨 | 女贞路"},
                          {"persons", "locations"}, 150)
    assert "【本章人物】哈利·波特、赫敏" in header
    assert "【本章地点】霍格沃茨、女贞路" in header
    assert "哈、利" not in header


def test_serialized_and_structured_relations_produce_the_same_phrases() -> None:
    relation = {"person_a": "哈利", "person_b": "罗恩", "relation_type": "friend"}
    flat = "person_a=哈利; person_b=罗恩; relation_type=friend; confidence=0.9"
    assert relation_phrases({"llm_relations": flat}) == relation_phrases({"llm_relations": [relation]})
    assert relation_phrases({"relations": "甲—朋友—乙 | 丙—同学—丁"}) == ["甲—朋友—乙", "丙—同学—丁"]


def test_contextual_cache_changes_with_text_or_model_even_when_ids_are_unchanged() -> None:
    def digest(texts, model="BAAI/bge-m3"):
        return slice_digest("book", {"persons"}, 150, ["id1"], texts, model)

    assert digest(["【人物】哈、利\n正文"]) != digest(["【人物】哈利\n正文"])
    assert digest(["同一文本"]) != digest(["同一文本"], "other-model")
    assert digest(["同一文本"]) == digest(["同一文本"])
