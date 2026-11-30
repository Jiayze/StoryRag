from __future__ import annotations

from threading import Event
from types import SimpleNamespace

import pytest

from core import OperationCancelled
from retrieval.late_chunking import LateChunkingEmbeddings

torch = pytest.importorskip("torch")


class FakeTokenizer:
    model_max_length = 32
    model_input_names = ["input_ids", "attention_mask", "token_type_ids"]

    def __call__(self, text, *, add_special_tokens, truncation, return_offsets_mapping=False, return_special_tokens_mask=False):
        assert truncation is False
        entries = [(ord(char), (index, index + 1)) for index, char in enumerate(text) if not char.isspace()]
        result = {"input_ids": [token for token, _ in entries]}
        if add_special_tokens:
            result["input_ids"] = [1000, *result["input_ids"], 1001]
            result["special_tokens_mask"] = [1, *([0] * len(entries)), 1]
            result["token_type_ids"] = [0] * (len(entries) + 2)
        if return_offsets_mapping:
            result["offset_mapping"] = [offset for _, offset in entries]
        return result

class FakeModel:
    config = SimpleNamespace(max_position_embeddings=32)

    def __init__(self):
        self.windows = []

    def __call__(self, *, input_ids, attention_mask, token_type_ids):
        assert bool(attention_mask.all())
        assert not bool(token_type_ids.any())
        assert not torch.is_grad_enabled()
        ids = input_ids[0].tolist()
        self.windows.append(ids)
        context_sum = sum(ids[1:-1])
        # 假模型让每个 token 带有整个窗口信息；特殊 token 的极端值可检测池化污染。
        hidden = [
            [10000.0, -10000.0] if token in {1000, 1001} else [float(token), float(context_sum)]
            for token in ids
        ]
        return SimpleNamespace(last_hidden_state=torch.tensor([hidden]))


def _encoder(*, window=16, overlap=2):
    embedding = LateChunkingEmbeddings("fake-model", window_tokens=window, overlap_tokens=overlap)
    embedding._tokenizer = FakeTokenizer()
    embedding._encoder = FakeModel()
    embedding._torch = torch
    return embedding


def _chapter(text, *, start=100, chapter_id="chapter", extra_span=0):
    return SimpleNamespace(
        chapter_id=chapter_id, title=chapter_id, char_start=start,
        char_end=start + len(text) + extra_span, text=text,
    )


def _chunk(chapter, lo, hi, *, chunk_id="chunk", origin_shift=0):
    return SimpleNamespace(
        chunk_id=chunk_id, chapter_id=chapter.chapter_id,
        char_start=chapter.char_start + origin_shift + lo,
        char_end=chapter.char_start + origin_shift + hi,
        text=chapter.text[lo:hi], metadata={},
    )


def _expected(text, context):
    ids = [ord(char) for char in text if not char.isspace()]
    vector = torch.tensor([sum(ids) / len(ids), float(sum(ord(char) for char in context if not char.isspace()))])
    return (vector / vector.norm()).tolist()


def test_chunks_receive_shared_context_and_keep_input_order():
    embedding = _encoder()
    chapter = _chapter("abcdef")
    chunks = [_chunk(chapter, 3, 6, chunk_id="second"), _chunk(chapter, 0, 3, chunk_id="first")]

    vectors = embedding.embed_chunks([chapter], chunks)

    assert vectors[0] == pytest.approx(_expected("def", "abcdef"))
    assert vectors[1] == pytest.approx(_expected("abc", "abcdef"))
    assert len(embedding._encoder.windows) == 1
    assert vectors[0] != pytest.approx(embedding.embed_documents(["def"])[0])
    assert sum(value * value for value in vectors[0]) == pytest.approx(1.0)


def test_query_and_independent_documents_use_same_mean_pooling_without_specials():
    embedding = _encoder()

    query = embedding.embed_query("abc")

    assert query == pytest.approx(_expected("abc", "abc"))
    assert query == pytest.approx(embedding.embed_documents(["abc"])[0])
    assert embedding._encoder.windows == [[1000, 97, 98, 99, 1001]] * 2


def test_chunk_crossing_regular_windows_gets_a_complete_window():
    embedding = _encoder(window=8, overlap=1)
    chapter = _chapter("abcdefghijkl")
    chunk = _chunk(chapter, 4, 8)

    vector = embedding.embed_chunks([chapter], [chunk])[0]

    assert vector == pytest.approx(_expected("efgh", "defghi"))
    assert embedding._encoder.windows == [[1000, *map(ord, "defghi"), 1001]]
    assert len(embedding._encoder.windows[0]) <= embedding.window_tokens


def test_chunk_equal_to_content_capacity_remains_complete_at_boundary():
    embedding = _encoder(window=8, overlap=1)
    chapter = _chapter("abcdefghijkl")

    vector = embedding.embed_chunks([chapter], [_chunk(chapter, 4, 10)])[0]

    assert vector == pytest.approx(_expected("efghij", "efghij"))


def test_oversized_chunk_fails_instead_of_pooling_partial_text():
    embedding = _encoder(window=8, overlap=1)
    chapter = _chapter("abcdefghijkl")

    with pytest.raises(ValueError, match="超过.*窗口容量.*请减小 chunk"):
        embedding.embed_chunks([chapter], [_chunk(chapter, 1, 8)])

    assert embedding._encoder.windows == []


def test_recover_origin_after_preprocessing_strips_leading_and_trailing_whitespace():
    embedding = _encoder()
    chapter = _chapter("abcdef", extra_span=5)
    chunks = [_chunk(chapter, 0, 3, origin_shift=2), _chunk(chapter, 3, 6, origin_shift=2)]

    vectors = embedding.embed_chunks([chapter], chunks)

    assert vectors[0] == pytest.approx(_expected("abc", "abcdef"))
    assert vectors[1] == pytest.approx(_expected("def", "abcdef"))


def test_mismatched_chunk_text_fails_before_encoding():
    embedding = _encoder()
    chapter = _chapter("abcdef")
    chunk = _chunk(chapter, 0, 3)
    chunk.text = "wrong"

    with pytest.raises(ValueError, match="正文与字符区间不一致"):
        embedding.embed_chunks([chapter], [chunk])

    assert embedding._encoder.windows == []


def test_legacy_spans_recover_internal_newlines_and_accumulated_offset_drift():
    embedding = _encoder()
    chapter = _chapter("a\nb\ncdef\ngh")
    first = _chunk(chapter, 0, 3, chunk_id="first")
    first.text = "abc"
    second = _chunk(chapter, 3, 6, chunk_id="second")
    second.text = "def"
    third = _chunk(chapter, 6, 8, chunk_id="third")
    third.text = "gh"

    vectors = embedding.embed_chunks([chapter], [first, second, third])

    for vector, text in zip(vectors, ["abc", "def", "gh"], strict=False):
        assert vector == pytest.approx(_expected(text, chapter.text))
    assert [first.char_start, second.char_start, third.char_start] == [100, 103, 106]


def test_whitespace_recovery_rejects_repeated_text_without_a_reliable_position():
    embedding = _encoder()
    chapter = _chapter("ab\ncd xx ab\ncd")
    chunk = _chunk(chapter, 0, 4)
    chunk.text = "abcd"

    with pytest.raises(ValueError, match="位置不唯一"):
        embedding.embed_chunks([chapter], [chunk])

    assert embedding._encoder.windows == []


def test_whitespace_recovery_resolves_repeated_text_only_using_chunk_order():
    embedding = _encoder(window=24)
    chapter = _chapter("ab\ncd xx ab\ncd")
    repeated = _chunk(chapter, 4, 8, chunk_id="repeated")
    repeated.text = "abcd"
    repeated.chunk_index = 2
    anchor = _chunk(chapter, 3, 5, chunk_id="anchor")
    anchor.text = "xx"
    anchor.chunk_index = 1

    spans = embedding._chunk_char_spans(chapter, [repeated, anchor])

    assert spans == [(9, 14), (6, 8)]


def test_synthetic_role_index_is_encoded_independently_and_preserves_order():
    embedding = _encoder()
    chapter = _chapter("abcdef")
    synthetic = SimpleNamespace(
        chapter_id="synthetic", chunk_id="role", text="xy", char_start=0, char_end=0,
        metadata={"is_synthetic_role_index": True},
    )

    vectors = embedding.embed_chunks([chapter], [synthetic, _chunk(chapter, 0, 3)])

    assert vectors[0] == pytest.approx(_expected("xy", "xy"))
    assert vectors[1] == pytest.approx(_expected("abc", "abcdef"))


def test_missing_chapter_does_not_fall_back_to_independent_embedding():
    embedding = _encoder()
    chapter = _chapter("abcdef")

    with pytest.raises(ValueError, match="缺少章节正文"):
        embedding.embed_chunks([], [_chunk(chapter, 0, 3)])

    assert embedding._encoder.windows == []


def test_token_offsets_include_tokens_intersecting_both_chunk_boundaries():
    class PairTokenizer(FakeTokenizer):
        def __call__(self, text, **kwargs):
            if kwargs.get("add_special_tokens"):
                return super().__call__(text, **kwargs)
            return {"input_ids": [97, 98, 99], "offset_mapping": [(0, 2), (2, 4), (4, 6)]}

    embedding = _encoder()
    embedding._tokenizer = PairTokenizer()
    chapter = _chapter("abcdef")

    vector = embedding.embed_chunks([chapter], [_chunk(chapter, 1, 5)])[0]

    assert vector == pytest.approx(_expected("abc", "abc"))


@pytest.mark.parametrize("window,overlap", [(0, 0), (4, -1), (4, 4)])
def test_invalid_window_settings_fail_without_loading(window, overlap):
    with pytest.raises(ValueError, match="窗口必须为正数"):
        LateChunkingEmbeddings("fake-model", window_tokens=window, overlap_tokens=overlap)


def test_special_tokens_and_model_limit_are_part_of_window_budget():
    with pytest.raises(ValueError, match="扣除 special tokens"):
        _encoder(window=4, overlap=2).embed_query("a")
    with pytest.raises(ValueError, match="超过模型 token 上限"):
        _encoder(window=33).embed_query("a")
    with pytest.raises(ValueError, match="独立文本含.*超过"):
        _encoder(window=5, overlap=1).embed_query("abcd")


def test_empty_input_and_cancellation_do_not_load_model():
    embedding = LateChunkingEmbeddings("missing-model")
    assert embedding.embed_chunks([], []) == []
    assert embedding.embed_documents([]) == []
    assert embedding._tokenizer is None
    event = Event()
    event.set()
    embedding.cancel_event = event

    with pytest.raises(OperationCancelled):
        embedding.embed_query("abc")

    assert embedding._tokenizer is None


def test_non_empty_text_with_no_tokens_is_rejected():
    with pytest.raises(ValueError, match="没有 token"):
        _encoder().embed_query("  ")
