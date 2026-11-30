from __future__ import annotations

from core.config import (
    BGE_QUERY_PREFIX as BGE_QUERY_PREFIX,
    CHROMA_COLLECTION_NAME as CHROMA_COLLECTION_NAME,
    CHROMA_DB_DIR as CHROMA_DB_DIR,
    DEFAULT_DENSE_WEIGHT as DEFAULT_DENSE_WEIGHT,
    DEFAULT_EXACT_KEYWORD_FIRST as DEFAULT_EXACT_KEYWORD_FIRST,
    DEFAULT_FETCH_K as DEFAULT_FETCH_K,
    DEFAULT_KEYWORD_FETCH_K as DEFAULT_KEYWORD_FETCH_K,
    DEFAULT_LEXICAL_WEIGHT as DEFAULT_LEXICAL_WEIGHT,
    DEFAULT_MAX_DISTANCE as DEFAULT_MAX_DISTANCE,
    DEFAULT_MAX_KEYWORDS as DEFAULT_MAX_KEYWORDS,
    DEFAULT_METADATA_WEIGHT as DEFAULT_METADATA_WEIGHT,
    DEFAULT_MIN_HYBRID_SCORE as DEFAULT_MIN_HYBRID_SCORE,
    DEFAULT_POSITION_WEIGHT as DEFAULT_POSITION_WEIGHT,
    DEFAULT_RELATION_WEIGHT as DEFAULT_RELATION_WEIGHT,
    DEFAULT_RERANK_BATCH as DEFAULT_RERANK_BATCH,
    DEFAULT_RERANK_CACHE as DEFAULT_RERANK_CACHE,
    DEFAULT_RERANK_ENABLED as DEFAULT_RERANK_ENABLED,
    DEFAULT_RERANK_FUSION as DEFAULT_RERANK_FUSION,
    DEFAULT_RERANK_MAX_RETRIES as DEFAULT_RERANK_MAX_RETRIES,
    DEFAULT_RERANK_MODEL as DEFAULT_RERANK_MODEL,
    DEFAULT_RERANK_TIMEOUT as DEFAULT_RERANK_TIMEOUT,
    DEFAULT_RERANK_TOP_N as DEFAULT_RERANK_TOP_N,
    DEFAULT_RERANK_WEIGHT as DEFAULT_RERANK_WEIGHT,
    DEFAULT_SUMMARY_WEIGHT as DEFAULT_SUMMARY_WEIGHT,
    DEFAULT_TOP_K as DEFAULT_TOP_K,
    EMBEDDING_BATCH_SIZE as EMBEDDING_BATCH_SIZE,
    EMBEDDING_CONCURRENCY as EMBEDDING_CONCURRENCY,
    EMBEDDING_MAX_RETRIES as EMBEDDING_MAX_RETRIES,
    EMBEDDING_MODE as EMBEDDING_MODE,
    EMBEDDING_MODEL as EMBEDDING_MODEL,
    EMBEDDING_MODEL_DEFAULT,
    EMBEDDING_REQUEST_TIMEOUT as EMBEDDING_REQUEST_TIMEOUT,
    LATE_CHUNKING_CACHE_DIR as LATE_CHUNKING_CACHE_DIR,
    LATE_CHUNKING_DEVICE as LATE_CHUNKING_DEVICE,
    LATE_CHUNKING_MODEL as LATE_CHUNKING_MODEL,
    LATE_CHUNKING_OVERLAP_TOKENS as LATE_CHUNKING_OVERLAP_TOKENS,
    LATE_CHUNKING_WINDOW_TOKENS as LATE_CHUNKING_WINDOW_TOKENS,
    MAX_DISTANCE as MAX_DISTANCE,
    MIN_KNOWN_PERSON_FREQUENCY as MIN_KNOWN_PERSON_FREQUENCY,
    PROCESSED_DIR as PROCESSED_DIR,
)
from core.settings import get_settings

# 配置已收口至 core.config(上方导入后再导出);此处仅保留派生常量与
# SILICONFLOW embedding 凭证/模型名(按调用实时读取,运行时改设置即时生效)。
RELATIONS_PATH = PROCESSED_DIR / "relations.jsonl"
CHUNKS_PATH = PROCESSED_DIR / "chunks.jsonl"


def embedding_api_base() -> str:
    """实时读取 SiliconFlow API Base;为空时回退到默认地址。"""
    return (get_settings().get("SILICONFLOW_API_BASE") or "").strip() or "https://api.siliconflow.cn/v1"


def embedding_api_key() -> str:
    """实时读取 SiliconFlow API Key。"""
    return (get_settings().get("SILICONFLOW_API_KEY") or "").strip()


def embedding_model() -> str:
    """实时读取 embedding 模型名;未配置时回退到 core.config 的默认值。"""
    value = get_settings().values.get("RAG_EMBEDDING_MODEL")
    return EMBEDDING_MODEL if value is None else value.strip() or EMBEDDING_MODEL_DEFAULT


def embedding_mode() -> str:
    mode = (get_settings().get("RAG_EMBEDDING_MODE") or EMBEDDING_MODE).strip().lower()
    if mode not in {"api", "late_chunking"}:
        raise ValueError("RAG_EMBEDDING_MODE 必须是 api 或 late_chunking。")
    return mode


def embedding_collection_metadata() -> dict[str, object]:
    """记录向量的生成方式；同维度的不同池化方式不能混入一个集合。"""
    metadata = dict(COLLECTION_METADATA)
    settings = get_settings()
    mode = embedding_mode()
    metadata.update(embedding_model=embedding_model(), embedding_mode=mode, embedding_pooling="provider")
    if mode == "late_chunking":
        metadata.update(
            embedding_model=(settings.get("RAG_LATE_CHUNKING_MODEL") or LATE_CHUNKING_MODEL).strip(),
            embedding_pooling="mean",
            late_chunking_window_tokens=int(settings.get("RAG_LATE_CHUNKING_WINDOW_TOKENS", str(LATE_CHUNKING_WINDOW_TOKENS))),
            late_chunking_overlap_tokens=int(settings.get("RAG_LATE_CHUNKING_OVERLAP_TOKENS", str(LATE_CHUNKING_OVERLAP_TOKENS))),
        )
    return metadata


def rerank_api_base() -> str:
    """重排接口 base;默认复用 SiliconFlow(与 embedding 同源)。

    留了 ``RAG_RERANK_API_BASE`` 单独覆盖的余地,以便将来把重排换到别的供应商
    (如本地部署的 vLLM/Infinity)而不动 embedding 配置。
    """
    return (get_settings().get("RAG_RERANK_API_BASE") or "").strip() or embedding_api_base()


def rerank_api_key() -> str:
    """重排接口 key;默认复用 SiliconFlow 的 key。"""
    return (get_settings().get("RAG_RERANK_API_KEY") or "").strip() or embedding_api_key()


COLLECTION_METADATA = {
    "description": "Local StoryRAG knowledge base",
    "embedding_model": EMBEDDING_MODEL,
}
COLLECTION_CONFIGURATION = {"hnsw": {"space": "cosine"}}


QUESTION_PHRASES = (
    "请问",
    "告诉我",
    "介绍一下",
    "解释一下",
    "是什么",
    "是谁",
    "在哪里",
    "为什么",
    "怎么样",
    "怎么",
    "如何",
    "多少",
    "哪一个",
    "哪位",
    "哪个",
    "什么",
    "吗",
    "么",
    "呢",
    "呀",
    "啊",
)

STOP_KEYWORDS = {
    "请问",
    "告诉我",
    "介绍",
    "介绍一下",
    "解释",
    "解释一下",
    "一下",
    "是什么",
    "是谁",
    "怎么",
    "怎么样",
    "如何",
    "为什么",
    "什么",
    "哪个",
    "哪位",
    "哪一个",
    "多少",
    "哪里",
    "在哪里",
    "相关",
    "有关",
    "内容",
    "情况",
    "问题",
    "答案",
    "吗",
    "么",
    "呢",
    "呀",
}

QUERY_PERSON_STOPWORDS = STOP_KEYWORDS | {
    "关系",
    "人物",
    "角色",
    "剧情",
    "章节",
    "地点",
    "事件",
    "故事",
    "小说",
    "内容",
    "结局",
    "老师",
    "教授",
    "导师",
    "敌人",
    "朋友",
    "家人",
}

RELATION_TYPE_HINTS = {
    "family": {"家人", "亲人", "父亲", "母亲", "兄弟", "姐妹", "夫妻", "亲属"},
    "friend": {"朋友", "友情", "好友", "同伴"},
    "mentor": {"老师", "教授", "导师", "师父", "指导"},
    "enemy": {"敌人", "仇人", "对手"},
    "helper": {"帮助", "帮忙", "保护", "援助"},
}

RELATION_QUERY_HINTS = {
    "关系",
    "冲突",
    "敌对",
    "朋友",
    "家人",
    "老师",
    "教授",
    "导师",
    "帮助",
    "仇人",
    "对手",
    "矛盾",
    "针对",
    "讨厌",
    "保护",
    "亲属",
}

RELATION_INTENT_PATTERNS = {
    "enemy": ("冲突", "敌对", "仇人", "对手", "矛盾", "针对", "讨厌"),
    "mentor": ("老师", "教授", "导师", "指导", "教导"),
    "family": ("家人", "亲人", "父亲", "母亲", "兄弟", "姐妹", "亲属"),
    "friend": ("朋友", "友情", "好友", "同伴"),
    "helper": ("帮助", "帮忙", "保护", "救助", "援助"),
}

LOCATION_SUFFIXES = (
    "路",
    "街",
    "巷",
    "村",
    "镇",
    "城",
    "市",
    "省",
    "国",
    "学校",
    "学院",
    "餐厅",
    "图书馆",
    "教室",
    "医院",
    "车站",
    "庄园",
    "城堡",
    "办公室",
    "宿舍",
)

OBJECT_HINTS = (
    "魔法石",
    "魔杖",
    "扫帚",
    "地图",
    "日记",
    "项链",
    "戒指",
    "钥匙",
    "信",
    "斗篷",
    "长袍",
    "眼镜",
)

EVENT_HINTS = (
    "遇见",
    "收到",
    "发现",
    "进入",
    "离开",
    "前往",
    "逃离",
    "战斗",
    "袭击",
    "死亡",
    "出生",
    "出现",
    "救下",
    "阻止",
    "帮助",
    "争吵",
)

PERSON_TITLE_SUFFIXES = ("教授", "老师", "导师", "先生", "女士", "夫人", "小姐", "同学", "校长")
PERSON_QUERY_NOISE = (
    "第一",
    "第二",
    "第三",
    "出现",
    "冲突",
    "关系",
    "什么",
    "哪个",
    "哪里",
    "章节",
    "在哪",
    "一次",
    "想",
    "叫",
    "吗",
    "呢",
    "啊",
)

PERSON_NAME_BLACKLIST = {
    "第一",
    "第二",
    "第三",
    "朋友",
    "男孩",
    "女孩",
    "教授",
    "老师",
    "导师",
    "先生",
    "女士",
    "夫人",
    "小姐",
    "校长",
    "是吗",
    "谢谢",
    "当然",
    "终于",
    "怎么",
    "真的",
}

