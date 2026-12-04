"""``retrieval.ranking`` 诊断参数 ``diagnostics`` 的离线测试。

``retrieve_context`` / ``_rank_candidates`` / ``_apply_rerank`` 接受一个可选的
``dict[str, list[str]]``,按检索阶段记录有序的块 ID。本文件覆盖这 8 个阶段键::

    merged_candidates -> pre_rerank -> rerank_input -> post_rerank
    -> post_filter -> post_priority -> selected_top_k -> final_output

所有用例都用 fake 数据库 + monkeypatch 截断真实 embedding、向量检索、关系索引与
cross-encoder 重排:不联网、不打开真实 ``chroma_db``、不依赖本机语料内容。
"""

from __future__ import annotations

from threading import Event
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

from core import OperationCancelled
from retrieval import ranking
from retrieval.models import QueryPlan

# 非空集合上 retrieve_context 必须写满的阶段键(诊断接口的完整契约)。
DIAGNOSTIC_KEYS = frozenset(
    {
        "merged_candidates",
        "pre_rerank",
        "rerank_input",
        "post_rerank",
        "post_filter",
        "post_priority",
        "selected_top_k",
        "final_output",
    }
)

# 三路共用候选的正文;彼此不相似,避免 _select_diverse 因内容重复而延迟选取。
TEXT_ALPHA = "少年在雪地里捡到了同伴的围巾。"
TEXT_BETA = "旧钟楼在午夜敲响了十三下。"
TEXT_GAMMA = "船长把航海图折好塞进外套口袋。"

# 只保留 dense 权重:候选分恰好等于归一化距离分,断言不依赖手写先验的细节。
DENSE_ONLY_WEIGHTS = {
    "dense_weight": 1.0,
    "lexical_weight": 0.0,
    "metadata_weight": 0.0,
    "summary_weight": 0.0,
    "relation_weight": 0.0,
    "position_weight": 0.0,
}


def _query_plan(
    *,
    original_query: str = "温水后来去了哪里",
    keywords: list[str] | None = None,
    persons: list[str] | None = None,
    target_volume_index: int | None = None,
) -> QueryPlan:
    return QueryPlan(
        original_query=original_query,
        core_question=original_query,
        retrieval_focus=original_query,
        premise_claims=[],
        retrieval_query=original_query,
        keywords=["温水"] if keywords is None else keywords,
        persons=persons or [],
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


def _doc(chunk_id: str, text: str, **metadata) -> Document:
    """构造带 ``chunk_id`` 的候选块;diagnostics 记录的正是这个 ID。"""
    return Document(
        page_content=text,
        metadata={"chunk_id": chunk_id, "source": "book.txt", "corpus_name": "book", **metadata},
    )


@pytest.mark.parametrize("stage", ["search", "rerank"])
def test_retrieval_stops_on_cancellation(stage, offline_retrieval, monkeypatch):
    cancel_event = Event()
    candidate = _doc("a", TEXT_ALPHA)

    def search(**_kwargs):
        if stage == "search":
            cancel_event.set()
        return [(candidate, 0.1)]

    def rerank(_query, _documents, *, cancel_event, **_kwargs):
        assert stage == "rerank"
        cancel_event.set()
        return [0.5]

    offline_retrieval.install_search(search)
    monkeypatch.setattr(ranking, "rerank_documents", rerank)
    with pytest.raises(OperationCancelled):
        ranking.retrieve_context(
            _FakeDB(),
            "温水后来去了哪里",
            query_plan=_query_plan(),
            rerank_enabled=True,
            rerank_weight=0.3,
            expand_neighbors=False,
            cancel_event=cancel_event,
        )


def _routes(*, dense=(), keyword=(), volume=()):
    """按召回路径返回候选(``(doc, distance)``),模拟多路召回。

    分流依据与 ``ranking`` 的调用方式一致:带 ``where_document`` 的是关键词路,
    只带 ``filter`` 的是分卷路,两者都没有的是全局 dense 路。
    """

    def handler(*, k, filter=None, where_document=None):
        if where_document is not None:
            return list(keyword)
        if filter is not None:
            return list(volume)
        return list(dense)

    return handler


def _ranked_routes():
    """三个距离递增的候选:粗排次序固定为 alpha > beta > gamma。"""

    def handler(*, k, filter=None, where_document=None):
        if where_document is not None:
            return []
        return [
            (_doc("alpha", TEXT_ALPHA), 0.1),
            (_doc("beta", TEXT_BETA), 0.4),
            (_doc("gamma", TEXT_GAMMA), 0.7),
        ]

    return handler


class _FakeCollection:
    """只实现 ranking 用到的 ``count`` / ``get``,不会触碰真实 Chroma。"""

    def __init__(self, count: int) -> None:
        self._count = count

    def count(self) -> int:
        return self._count

    def get(self, ids=None, where=None, where_document=None, include=None, limit=None):
        # 组合关键词精确召回走这里;离线用例不需要它返回内容。
        return {"ids": [], "documents": [], "metadatas": []}


class _FakeDB:
    def __init__(self, count: int = 100) -> None:
        self._collection = _FakeCollection(count)


@pytest.fixture
def offline_retrieval(monkeypatch):
    """离线检索夹具:embedding / 向量检索 / 关系索引 / 重排全部替换为可控 fake。"""
    search_calls: list[dict] = []
    rerank_calls: list[dict] = []
    embed_calls: list[str] = []

    def install_search(handler):
        """handler(*, k, filter, where_document) -> list[(Document, distance)]。"""

        def fake_search(_db, _embedding, *, k, filter=None, where_document=None):
            search_calls.append({"k": k, "filter": filter, "where_document": where_document})
            return list(handler(k=k, filter=filter, where_document=where_document))

        monkeypatch.setattr(ranking, "similarity_search_with_score_by_embedding", fake_search)

    def install_rerank(scorer):
        """scorer(documents) -> list[float | None];保持 rerank_documents 的原接口。"""

        def fake_rerank(query, documents, *, model=None, timeout=None, **_kwargs):
            rerank_calls.append({"query": query, "documents": list(documents)})
            return list(scorer(list(documents)))

        monkeypatch.setattr(ranking, "rerank_documents", fake_rerank)

    def record_embed(_db, query_text):
        embed_calls.append(query_text)
        return [0.1, 0.2]

    monkeypatch.setattr(ranking, "embed_query_once", record_embed)
    monkeypatch.setattr(ranking, "load_relation_index", lambda *_args, **_kwargs: {})
    # 默认拦死向量检索:忘记安装 fake 的用例必须显式失败,而不是打真实库。
    install_search(lambda **_: pytest.fail("测试未显式安装 fake 向量检索"))
    install_rerank(lambda _: pytest.fail("测试未显式安装 fake 重排"))

    return SimpleNamespace(
        install_search=install_search,
        install_rerank=install_rerank,
        search_calls=search_calls,
        rerank_calls=rerank_calls,
        embed_calls=embed_calls,
    )


def test_merged_candidates_merge_every_route_and_deduplicate(offline_retrieval) -> None:
    """merged_candidates 是各路召回并集:重复块去重、来源合并、顺序按首次出现。"""
    offline_retrieval.install_search(
        _routes(
            dense=[(_doc("1", "温水和同伴在雪地里走散了。"), 0.2), (_doc("2", "温水在旧钟楼里等了一整夜。"), 0.3)],
            # 分卷路重复召回 1,但距离更近:应替换候选却仍只占一个 ID。
            volume=[(_doc("3", "第3卷里写到了北境的暴风雪。"), 0.1), (_doc("1", "温水和同伴在雪地里走散了。"), 0.15)],
            # 关键词路重复召回 2,并带来新块 4。
            keyword=[(_doc("2", "温水在旧钟楼里等了一整夜。"), 0.25), (_doc("4", "温水把航海图折好塞进外套。"), 0.4)],
        )
    )
    diagnostics: dict[str, list[str]] = {}

    result = ranking.retrieve_context(
        _FakeDB(),
        "第3卷温水后来去了哪里",
        query_plan=_query_plan(keywords=["温水"], target_volume_index=3),
        top_k=4,
        expand_neighbors=False,
        exact_keyword_first=False,
        min_hybrid_score=0.0,
        rerank_enabled=False,
        diagnostics=diagnostics,
        **DENSE_ONLY_WEIGHTS,
    )

    # 三路一共返回 6 行,但 chunk_id 只有 4 个。
    assert [call["where_document"] for call in offline_retrieval.search_calls] == [
        None,
        None,
        {"$contains": "温水"},
    ]
    assert [call["filter"] for call in offline_retrieval.search_calls] == [
        None,
        {"volume_index": 3},
        None,
    ]
    assert diagnostics["merged_candidates"] == ["1", "2", "3", "4"]
    assert len(diagnostics["merged_candidates"]) == len(set(diagnostics["merged_candidates"]))

    # 去重不是丢来源:多路命中的块要保留合并后的 retrieval_sources。
    sources = {
        item.document.metadata["chunk_id"]: item.document.metadata["retrieval_sources"]
        for item in result.chunks
    }
    assert sources == {
        "1": ["dense", "volume"],
        "2": ["dense", "keyword"],
        "3": ["volume"],
        "4": ["keyword"],
    }
    # 候选池是排序前的并集,粗排阶段必须能看到全部 4 个块。
    assert set(diagnostics["pre_rerank"]) == {"1", "2", "3", "4"}


def test_rerank_top_n_limits_rerank_input_and_follows_model_scores(offline_retrieval) -> None:
    """rerank_top_n 只截取粗排前 N 名送重排,post_rerank 反映模型分而非原次序。"""
    offline_retrieval.install_search(_ranked_routes())
    offline_retrieval.install_rerank(
        lambda documents: [{TEXT_ALPHA: 0.1, TEXT_BETA: 0.9}[text] for text in documents]
    )
    diagnostics: dict[str, list[str]] = {}

    result = ranking.retrieve_context(
        _FakeDB(),
        "温水后来去了哪里",
        query_plan=_query_plan(keywords=[]),
        top_k=3,
        expand_neighbors=False,
        min_hybrid_score=0.0,
        rerank_enabled=True,
        rerank_top_n=2,
        rerank_weight=0.5,
        diagnostics=diagnostics,
        **DENSE_ONLY_WEIGHTS,
    )

    assert diagnostics["pre_rerank"] == ["alpha", "beta", "gamma"]
    assert diagnostics["rerank_input"] == ["alpha", "beta"]
    # 只有前 2 名被送进模型:被截断的 gamma 不该出现在任何一次请求里。
    assert offline_retrieval.rerank_calls[0]["documents"] == [TEXT_ALPHA, TEXT_BETA]
    assert len(offline_retrieval.rerank_calls) == 1
    # 模型分把 beta(0.9)顶到 alpha(0.1)之前,gamma 未参与重排。
    assert diagnostics["post_rerank"] == ["beta", "alpha", "gamma"]
    assert diagnostics["final_output"] == ["beta", "alpha", "gamma"]
    by_id = {item.document.metadata["chunk_id"]: item for item in result.chunks}
    assert by_id["beta"].rerank_score > by_id["alpha"].rerank_score
    assert by_id["gamma"].rerank_score == 0.0


def test_rerank_top_n_zero_sends_every_candidate_to_rerank(offline_retrieval) -> None:
    """top_n=0 表示不截断:整个候选池都进 rerank_input。"""
    offline_retrieval.install_search(_ranked_routes())
    offline_retrieval.install_rerank(
        lambda documents: [{TEXT_ALPHA: 0.1, TEXT_BETA: 0.5, TEXT_GAMMA: 0.9}[text] for text in documents]
    )
    diagnostics: dict[str, list[str]] = {}

    ranking.retrieve_context(
        _FakeDB(),
        "温水后来去了哪里",
        query_plan=_query_plan(keywords=[]),
        top_k=3,
        expand_neighbors=False,
        min_hybrid_score=0.0,
        rerank_enabled=True,
        rerank_top_n=0,
        rerank_weight=1.0,
        diagnostics=diagnostics,
        **DENSE_ONLY_WEIGHTS,
    )

    assert diagnostics["rerank_input"] == ["alpha", "beta", "gamma"]
    assert offline_retrieval.rerank_calls[0]["documents"] == [TEXT_ALPHA, TEXT_BETA, TEXT_GAMMA]
    # 权重 1.0 时次序完全由模型分决定:粗排最后一名翻到最前。
    assert diagnostics["post_rerank"] == ["gamma", "beta", "alpha"]


def test_rerank_disabled_keeps_pre_and_post_rerank_identical(offline_retrieval) -> None:
    """重排关闭时 rerank_input 为空、不会调用模型,前后阶段次序完全一致。"""
    offline_retrieval.install_search(_ranked_routes())
    offline_retrieval.install_rerank(
        lambda documents: pytest.fail("重排关闭时不得调用 rerank_documents")
    )
    diagnostics: dict[str, list[str]] = {}

    ranking.retrieve_context(
        _FakeDB(),
        "温水后来去了哪里",
        query_plan=_query_plan(keywords=[]),
        top_k=3,
        expand_neighbors=False,
        min_hybrid_score=0.0,
        rerank_enabled=False,
        rerank_top_n=3,
        rerank_weight=0.5,
        diagnostics=diagnostics,
        **DENSE_ONLY_WEIGHTS,
    )

    assert offline_retrieval.rerank_calls == []
    assert diagnostics["rerank_input"] == []
    assert diagnostics["pre_rerank"] == ["alpha", "beta", "gamma"]
    assert diagnostics["post_rerank"] == diagnostics["pre_rerank"]
    assert diagnostics["post_filter"] == diagnostics["pre_rerank"]
    assert diagnostics["post_priority"] == diagnostics["pre_rerank"]
    assert diagnostics["selected_top_k"] == diagnostics["pre_rerank"]
    assert diagnostics["final_output"] == diagnostics["pre_rerank"]


def test_score_threshold_removes_gold_from_pool_but_not_from_candidates(offline_retrieval) -> None:
    """阈值过滤发生在候选池之后:pre_rerank 里仍有 gold,post_filter 里已没有。"""

    def routes():
        def handler(*, k, filter=None, where_document=None):
            if where_document is not None:
                return []
            # gold 距离最远 => dense 分 0,会被阈值剔除;noise 分数最高。
            return [(_doc("gold-1", "雪地里的围巾属于失踪的同伴。"), 0.9), (_doc("noise-1", "旧钟楼在午夜敲响了十三下。"), 0.1)]

        return handler

    plan = _query_plan(keywords=[])
    offline_retrieval.install_search(routes())
    filtered: dict[str, list[str]] = {}
    ranking.retrieve_context(
        _FakeDB(),
        "围巾是谁的",
        query_plan=plan,
        top_k=2,
        expand_neighbors=False,
        min_hybrid_score=0.5,
        rerank_enabled=False,
        diagnostics=filtered,
        **DENSE_ONLY_WEIGHTS,
    )

    assert set(filtered["merged_candidates"]) == {"gold-1", "noise-1"}
    assert "gold-1" in filtered["pre_rerank"]
    assert filtered["post_filter"] == ["noise-1"]
    assert "gold-1" not in filtered["final_output"]

    # 同一份 fake 输入把阈值降到 0:gold 立刻回到结果里,证明它是被阈值删掉的,
    # 而不是根本没被召回 —— 最终结果不能拿来当候选池用。
    offline_retrieval.install_search(routes())
    kept: dict[str, list[str]] = {}
    ranking.retrieve_context(
        _FakeDB(),
        "围巾是谁的",
        query_plan=plan,
        top_k=2,
        expand_neighbors=False,
        min_hybrid_score=0.0,
        rerank_enabled=False,
        diagnostics=kept,
        **DENSE_ONLY_WEIGHTS,
    )

    assert kept["post_filter"] == ["noise-1", "gold-1"]


def test_exact_keyword_first_overrides_model_order_only_when_enabled(offline_retrieval) -> None:
    """关键词优先开启时命中关键词的误导块排到模型高分块之前,关闭后恢复模型次序。"""

    def routes():
        def handler(*, k, filter=None, where_document=None):
            if where_document is not None:
                return []
            # 误导块正文命中关键词但分数最低;正确块分数最高却不含关键词。
            return [
                (_doc("misleading", "旧校舍的传闻里提到过狼的影子。"), 0.9),
                (_doc("correct", "少年在雪地里捡到了同伴的围巾。"), 0.1),
            ]

        return handler

    plan = _query_plan(original_query="狼后来去了哪里", keywords=["狼"])
    offline_retrieval.install_rerank(lambda documents: [0.1 if "狼" in text else 0.9 for text in documents])
    common = {
        "query_plan": plan,
        "top_k": 2,
        "expand_neighbors": False,
        "min_hybrid_score": 0.0,
        "rerank_enabled": True,
        "rerank_weight": 1.0,
        "rerank_top_n": 0,
        **DENSE_ONLY_WEIGHTS,
    }

    offline_retrieval.install_search(routes())
    enabled: dict[str, list[str]] = {}
    ranking.retrieve_context(_FakeDB(), "狼后来去了哪里", exact_keyword_first=True, diagnostics=enabled, **common)

    # 模型粗排本身没变,变的是优先级阶段。
    assert enabled["pre_rerank"] == ["correct", "misleading"]
    assert enabled["post_filter"] == ["correct", "misleading"]
    assert enabled["post_priority"] == ["misleading", "correct"]
    assert enabled["final_output"] == ["misleading", "correct"]

    offline_retrieval.install_search(routes())
    disabled: dict[str, list[str]] = {}
    ranking.retrieve_context(_FakeDB(), "狼后来去了哪里", exact_keyword_first=False, diagnostics=disabled, **common)

    assert disabled["post_filter"] == ["correct", "misleading"]
    assert disabled["post_priority"] == ["correct", "misleading"]
    assert disabled["final_output"] == ["correct", "misleading"]


def test_diagnostics_do_not_change_results_and_stale_keys_are_cleared(offline_retrieval) -> None:
    """同一 fake 输入下传/不传 diagnostics 结果完全一致,且复用的旧键被清空。"""
    offline_retrieval.install_search(_ranked_routes())
    common = {
        "query_plan": _query_plan(keywords=[]),
        "top_k": 3,
        "expand_neighbors": False,
        "min_hybrid_score": 0.0,
        "rerank_enabled": False,
        **DENSE_ONLY_WEIGHTS,
    }

    plain = ranking.retrieve_context(_FakeDB(), "温水后来去了哪里", **common)

    diagnostics: dict[str, list[str]] = {
        "merged_candidates": ["旧块"],
        "pre_rerank": ["旧块"],
        "custom": ["旧块"],
    }
    offline_retrieval.install_search(_ranked_routes())
    tracked = ranking.retrieve_context(_FakeDB(), "温水后来去了哪里", diagnostics=diagnostics, **common)

    plain_ids = [item.document.metadata["chunk_id"] for item in plain.chunks]
    assert plain_ids == ["alpha", "beta", "gamma"]
    assert [item.document.metadata["chunk_id"] for item in tracked.chunks] == plain_ids
    assert [item.score for item in tracked.chunks] == [item.score for item in plain.chunks]
    assert [item.ranking_score for item in tracked.chunks] == [item.ranking_score for item in plain.chunks]

    assert diagnostics["merged_candidates"] == plain_ids
    assert diagnostics["final_output"] == plain_ids
    assert set(diagnostics) >= DIAGNOSTIC_KEYS
    # 复用传入的旧键必须被清掉,阶段键也不会残留上一轮的内容。
    assert "custom" not in diagnostics
    assert all("旧块" not in ids for ids in diagnostics.values())


def test_empty_collection_clears_reused_diagnostics(offline_retrieval) -> None:
    """空集合提前返回:不检索、不 embedding,复用的 diagnostics 被清空且结果为空。"""
    offline_retrieval.install_search(lambda **_: pytest.fail("空集合不得触发向量检索"))
    diagnostics: dict[str, list[str]] = {"merged_candidates": ["旧块"], "custom": ["旧块"]}

    result = ranking.retrieve_context(
        _FakeDB(count=0),
        "温水后来去了哪里",
        query_plan=_query_plan(),
        expand_neighbors=False,
        diagnostics=diagnostics,
        **DENSE_ONLY_WEIGHTS,
    )

    assert result.chunks == []
    assert diagnostics == {}
    assert offline_retrieval.embed_calls == []
    assert offline_retrieval.search_calls == []
