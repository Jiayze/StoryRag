"""后续实验的边界、模型输入和评估口径回归，不访问真实库或 API。"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval" / "runners"))
import evaluate_retrieval_followup as followup
from test_retrieval_experiments import _chapter


@pytest.mark.parametrize("text", ["", " \n\t", "短章节。", "甲" * 10000,
                                  ("他说：“这是一个完整的段落。”\n" * 300)],
                         ids=["empty", "whitespace", "short", "long_unbroken", "paragraphs"])
def test_structural_chunks_cover_original_without_gaps_or_excess_overlap(text):
    spans = followup.structural_spans(text)
    compact = re.sub(r"\s+", "", text)
    if not compact:
        assert spans == []
        return
    assert spans[0][0] == 0 and spans[-1][1] == len(compact)
    assert all(0 <= lo < hi <= len(compact) and hi - lo <= 1600 for lo, hi in spans)
    assert all(second[0] == first[1] - 120 for first, second in zip(spans, spans[1:], strict=False))
    restored = compact[slice(*spans[0])] + "".join(compact[lo + 120:hi] for lo, hi in spans[1:])
    assert restored == compact


def test_structural_chunks_prefer_scene_boundary_to_nearer_sentence():
    raw = "甲" * 900 + "\n\n" + "乙" * 300 + "。" + "丙" * 1800
    assert followup.structural_spans(raw)[0] == (0, 900)


def test_structural_chunks_do_not_merge_closing_quote_into_next_block():
    raw = "甲" * 1199 + "！”" + "乙" * 1800
    assert followup.structural_spans(raw)[0] == (0, 1201)


def test_structural_rechunk_retains_correct_raw_coordinates():
    raw = (" 这是一个段落。\n" * 400)
    chapter = _chapter(text=raw, char_start=100)
    payload = followup.structural_rechunk([chapter])
    for text, meta in zip(payload["documents"], payload["metadatas"], strict=False):
        lo, hi = meta["char_start"] - 100, meta["char_end"] - 100
        assert re.sub(r"\s+", "", raw[lo:hi]) == text
    assert len(set(payload["ids"])) == len(payload["ids"])


def test_query_instruction_changes_only_query_not_its_content():
    from retrieval.config import BGE_QUERY_PREFIX

    text = BGE_QUERY_PREFIX + "哈利的父母是谁？"
    assert followup.query_text(text, followup.QWEN).endswith("\nQuery:哈利的父母是谁？")
    assert followup.query_text(text, "BAAI/bge-m3") == text


def test_truncated_vectors_and_queries_are_normalized_in_same_space():
    vectors = followup.unit([[3, 4, 12], [0, 0, 0]])
    assert np.isclose(np.linalg.norm(vectors[0]), 1)
    assert np.allclose(vectors[1], 0)
    truncated = followup.unit(vectors[:, :2])
    assert np.allclose(truncated[0], [0.6, 0.8])
    frozen = followup.FrozenQueries(["查询"], truncated[:1])
    assert frozen.embed_query("查询") == pytest.approx([0.6, 0.8])
    with pytest.raises(KeyError):
        frozen.embed_query("未知查询")


def test_dense_recall_has_real_negatives_and_mrr_is_capped_at_ten():
    # 十个强干扰块把 gold 推到第十一位；不能把它算作 MRR@10 命中。
    payload = {"ids": [f"n{i}" for i in range(10)] + ["gold"],
               "embeddings": np.array([[1, 0]] * 10 + [[0, 1]])}
    metrics = followup.dense_eval(payload, [{"id": "q", "gold_chunk_id": "gold"}], np.array([[1, 0]]))
    assert metrics["ranks"] == {"q": 11}
    assert metrics["mrr10"] == 0 and metrics["r10"] == 0 and metrics["r56"] == 100


def test_exact_search_uses_database_filter_and_stable_ties():
    from types import SimpleNamespace

    calls = []
    def get(**kwargs):
        calls.append(kwargs)
        return {"ids": ["b", "a"]}
    db = SimpleNamespace(_collection=SimpleNamespace(get=get))
    payload = {"ids": ["excluded", "b", "a"], "documents": ["过滤掉的", "乙", "甲"],
               "metadatas": [{"chunk_id": i} for i in ("excluded", "b", "a")],
               "embeddings": np.array([[1, 0], [0, 1], [0, 1]])}
    search = followup.exact_search_for(payload, db)
    result = search(db, [1, 1], k=2, filter={"volume_index": 2}, where_document={"$contains": "人物"})
    assert [document.id for document, _distance in result] == ["a", "b"]
    assert calls[0]["where"] == {"volume_index": 2}
    assert calls[0]["where_document"] == {"$contains": "人物"}
    search(db, [1, 0], k=1, filter={"volume_index": 2}, where_document={"$contains": "人物"})
    assert len(calls) == 1
    with pytest.raises(ValueError):
        search(object(), [1, 1], k=2)


def test_semantic_ablation_keeps_source_and_volume_provenance():
    meta = {"doc_id": "doc", "char_start": 10, "volume_index": 2, "chapter": "章节",
            "persons": "哈利", "chapter_summary": "摘要", "llm_relations": "关系",
            "relations_0": "关系", "keywords": "关键词"}
    assert followup.semantic_metadata_off(meta) == {
        "doc_id": "doc", "char_start": 10, "volume_index": 2, "chapter": "章节",
    }
    assert followup.is_role_index({"is_synthetic_role_index": True})
    assert not followup.is_role_index({"chapter_index": 1, "chapter": "文中讨论角色总表"})


def test_query_ablation_restores_functions_even_on_failure():
    from retrieval import query, ranking

    aliases, names = query.relevant_alias_entries, query.load_known_person_names
    relations = ranking.load_relation_index
    with pytest.raises(RuntimeError), followup.query_features_disabled(True, relations=True):
        assert query.relevant_alias_entries("测试", ["语料"]) == []
        assert query.load_known_person_names(["语料"]) == set()
        assert ranking.load_relation_index(["语料"]) == {}
        raise RuntimeError("中断实验")
    assert query.relevant_alias_entries is aliases and query.load_known_person_names is names
    assert ranking.load_relation_index is relations


def test_late_windows_cover_full_spans_across_boundaries():
    from evaluate_late_followup import covering_windows

    spans = [(0, 7), (6, 13), (13, 20)]
    windows, assignments = covering_windows(20, 10, spans)
    assert len(windows) > 1
    for (lo, hi), assigned in zip(spans, assignments, strict=False):
        assert windows[assigned][0] <= lo < hi <= windows[assigned][1]
    assert windows[-1][1] == 20
    with pytest.raises(ValueError, match="窗口容量"):
        covering_windows(20, 6, spans)


@pytest.mark.parametrize("disabled", ["aliases", "names"])
def test_query_field_ablation_changes_only_requested_source(disabled):
    from retrieval import query

    aliases, names = query.relevant_alias_entries, query.load_known_person_names
    with followup.query_features_disabled(disabled):
        if disabled == "aliases":
            assert query.load_known_person_names is names
            assert query.relevant_alias_entries("查询", ["语料"]) == []
        else:
            assert query.relevant_alias_entries is aliases
            assert query.load_known_person_names(["语料"]) == set()
    assert query.relevant_alias_entries is aliases and query.load_known_person_names is names
