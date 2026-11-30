"""验证扩展评测的严格 gold 检查、排名指标与缓存隔离。"""

from types import SimpleNamespace

import numpy as np
import pytest

from eval.runners.evaluate_bge_late_chunking import (
    fingerprint,
    geometry,
    gold_ids,
    independent_embeddings,
    load_cache,
    metrics,
    rank_questions,
    save_cache,
)


def chunk(chunk_id, corpus, chapter):
    return SimpleNamespace(chunk_id=chunk_id, corpus_name=corpus, chapter_id=chapter, chapter_title=chapter, text=chunk_id)


def test_missing_gold_fails_instead_of_skipping():
    with pytest.raises(ValueError, match="不在完整候选池"):
        gold_ids({"id": "q", "gold_chunk_id": "missing"}, {"existing"})
    with pytest.raises(ValueError, match="合法"):
        gold_ids({"id": "q", "gold_chunk_ids": "bad-list"}, {"bad-list"})


def test_corpus_filter_and_multiple_gold_rank():
    chunks = [chunk("a", "A", "1"), chunk("b", "B", "2"), chunk("c", "A", "1")]
    vectors = np.asarray([[0.8, 0.6], [1.0, 0.0], [0.6, 0.8]])
    questions = [{"id": "q-A", "question": "问题 A", "corpus": "A", "gold_chunk_ids": ["c", "a"]},
                 {"id": "q-B", "question": "问题 B", "corpus": "B", "gold_chunk_id": "b"}]
    rows = rank_questions(vectors, np.asarray([[1.0, 0.0], [1.0, 0.0]]), questions, chunks)
    assert [row["corpus_name"] for row in rows] == ["A", "B"]
    assert len([row for row in rows if row["corpus_name"] == "A"]) == 1
    assert len([row for row in rows if row["corpus_name"] == "B"]) == 1
    assert rows[0]["corpus"]["gold_rank"] == 1
    assert rows[0]["global"]["gold_rank"] == 2
    assert rows[0]["corpus"]["candidate_count"] == 2
    assert rows[0]["global"]["top10"][0]["chunk_id"] == "b"
    assert metrics(rows, "global")["MRR@10"] == 0.75


def test_metrics_cutoff_and_mrr():
    rows = [{"corpus": {"gold_rank": rank}} for rank in (1, 3, 10, 11, 56, 57)]
    result = metrics(rows, "corpus")
    assert result["H@1"] == 1 / 6
    assert result["H@3"] == 2 / 6
    assert result["H@10"] == 3 / 6
    assert result["H@56"] == 5 / 6
    assert result["MRR@10"] == pytest.approx((1 + 1 / 3 + 1 / 10) / 6)


def test_cache_requires_matching_source_and_preserves_arrays(tmp_path):
    path = tmp_path / "cache.npz"
    key = fingerprint({"text": "正文", "window": 2048})
    arrays = {"vectors": np.eye(2, dtype=np.float32), "elapsed_seconds": np.asarray(2.0)}
    save_cache(path, key, arrays)
    assert load_cache(path, fingerprint({"text": "修改后", "window": 2048})) is None
    cached = load_cache(path, key)
    np.testing.assert_array_equal(cached["vectors"], arrays["vectors"])
    assert not list(tmp_path.glob("*.tmp.npz"))


def test_geometry_excludes_diagonal_and_tracks_same_chapter():
    chunks = [chunk("a", "A", "1"), chunk("b", "A", "1"), chunk("c", "A", "2")]
    vectors = np.asarray([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    result = geometry(vectors, chunks, vectors)
    assert result["off_diagonal"]["count"] == 3
    assert result["off_diagonal"]["mean"] == pytest.approx(1 / 3)
    assert result["same_chapter"]["mean"] == 1.0
    assert result["cosine_to_independent_mean"]["mean"] == 1.0


def test_batch_mean_excludes_special_and_padding():
    torch = pytest.importorskip("torch")

    class Tokenizer:
        model_max_length = 32
        padding_side = "right"

        def __call__(self, texts, **_kwargs):
            ids = [[1000, *[ord(char) for char in text], 1001] for text in texts]
            return {"input_ids": ids, "attention_mask": [[1] * len(row) for row in ids],
                    "special_tokens_mask": [[1, *([0] * (len(row) - 2)), 1] for row in ids]}

        def pad(self, examples, **_kwargs):
            length = max(len(example["input_ids"]) for example in examples)
            return {name: torch.tensor([example[name] + [0] * (length - len(example[name])) for example in examples])
                    for name in examples[0]}

    class Encoder:
        config = SimpleNamespace(max_position_embeddings=32)

        def __call__(self, input_ids, attention_mask):
            hidden = torch.stack((input_ids.float(), torch.full_like(input_ids, 100, dtype=torch.float32)), dim=-1)
            hidden[input_ids.eq(0) | input_ids.ge(1000)] = torch.tensor([10000.0, -10000.0])
            return SimpleNamespace(last_hidden_state=hidden)

    model = SimpleNamespace(_ensure_loaded=lambda: None, _tokenizer=Tokenizer(), _encoder=Encoder(), _torch=torch, device="cpu")
    result = independent_embeddings(model, ["a", "abc"], "测试批量", batch_size=2)
    expected = np.asarray([[97, 100], [98, 100]], dtype=np.float32)
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    np.testing.assert_allclose(result["mean"], expected, atol=1e-7)
    np.testing.assert_allclose(result["cls"], [[2 ** -0.5, -(2 ** -0.5)]] * 2, atol=1e-7)
