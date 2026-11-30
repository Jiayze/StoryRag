from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from core.config import (
    MIN_PERSON_FREQUENCY,
    MIN_RELATION_PERSON_FREQUENCY,
)
from core.text import DOTTED_NAME_BODY, normalize_name_dots, stable_id as _stable_id

from .schema import (
    ChunkArtifact,
    RelationArtifact,
)

TOKEN_PATTERN = re.compile(r"[\u4e00-\u9fff]{2,8}|[A-Za-z][A-Za-z0-9_-]{1,31}")

CN_NAME_PATTERN = re.compile(r"(?<![\u4e00-\u9fff])[\u4e00-\u9fff]{2,4}(?![\u4e00-\u9fff])")

EN_NAME_PATTERN = re.compile(r"\b[A-Z][a-z]{1,20}(?:\s+[A-Z][a-z]{1,20})?\b")

DOTTED_NAME_PATTERN = re.compile(rf"(?<![\u4e00-\u9fffA-Za-z·•・]){DOTTED_NAME_BODY}(?![\u4e00-\u9fffA-Za-z·•・])")

TITLED_NAME_PATTERN = re.compile(
    rf"({DOTTED_NAME_BODY}|[\u4e00-\u9fff]{{2,4}}|[A-Z][a-z]{{1,20}}(?:\s+[A-Z][a-z]{{1,20}})?)"
    r"(先生|太太|夫人|教授|小姐|同学|女士)"
)

INTRO_NAME_PATTERN = re.compile(rf"(?:名叫|叫做|叫|名为)({DOTTED_NAME_BODY}|[\u4e00-\u9fff]{{2,4}}|[A-Z][a-z]{{1,20}})")

NAME_CONTEXT_PATTERN = re.compile(r"(先生|太太|小姐|教授|同学|女士|男孩|女孩|夫人|老师|名叫|叫做|叫)")

LOCATION_HINT_PATTERN = re.compile(
    r"[\u4e00-\u9fffA-Za-z0-9]{1,20}(?:路|街|巷|村|镇|城|国|省|市|县|山|湖|岛|湾|宫|堡|苑|庄园|学校|学院)"
)

OBJECT_HINT_PATTERN = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]{1,20}(?:剑|石|镜|戒指|信|地图|魔杖|箱子|钥匙|书|日记|项链)")

EVENT_HINT_PATTERN = re.compile(
    r"[\u4e00-\u9fffA-Za-z0-9]{1,20}(?:遇见|收到|发现|进入|离开|前往|逃离|战斗|袭击|死亡|出生|出现)"
)

ALIAS_CONNECTOR_PATTERN = re.compile(r"(又叫|也叫|称为|被称为|化名|别名)")

RELATION_PATTERNS = (
    (
        "family",
        re.compile(r"(父亲|母亲|儿子|女儿|哥哥|姐姐|弟弟|妹妹|叔叔|阿姨|姨妈|舅舅|姑妈|表哥|表姐|表弟|表妹|夫妇|夫妻)"),
    ),
    ("friend", re.compile(r"(朋友|同伴|伙伴|搭档|挚友)")),
    ("enemy", re.compile(r"(敌人|仇人|死对头|对手)")),
    ("mentor", re.compile(r"(老师|教授|导师|师父)")),
    ("helper", re.compile(r"(帮助|照顾|保护|引导)")),
)

STOPWORDS = {
    "他们",
    "她们",
    "我们",
    "你们",
    "自己",
    "这个",
    "那个",
    "这里",
    "那里",
    "因为",
    "所以",
    "如果",
    "但是",
    "然后",
    "先生",
    "太太",
    "小姐",
    "时候",
    "事情",
    "地方",
    "里面",
    "外面",
    "已经",
    "没有",
    "不会",
    "不是",
    "就是",
    "什么",
    "拜托",
    "接着",
    "不错",
    "没错",
    "最后",
    "好吧",
    "不准",
    "不时",
    "不用",
    "不行",
    "不了",
    "绝不",
    "三天",
    "孩子",
    "面前",
    "侮辱",
    "教室",
    "妈妈",
    "爸爸",
    "男孩",
    "女孩",
    "女人",
    "男人",
    "老人",
    "人们",
    "大家",
    "之后",
    "不过",
    "可街",
    "在街",
    "一切",
    "一样",
    "后来",
    "这是",
    "的是",
    "这跟",
    "一边",
    "走开",
    "还有",
    "是的",
    "突然",
    "老头",
    "小子",
    "要我",
    "上坐",
    "下的",
    "话筒",
    "哎呀",
    "老爸",
    "主人",
    "和第",
}

NON_NAME_WORDS = {
    "是他",
    "是啊",
    "是吧",
    "好了",
    "很好",
    "当然",
    "我想",
    "走吧",
    "那么",
    "这时",
    "这么",
    "而且",
    "谢谢",
    "多谢",
    "啊哈",
    "好吗",
    "顿时",
    "低声",
    "确实",
    "立刻",
    "分之",
    "终于",
    "记住",
    "然而",
    "住嘴",
    "站台",
    "天哪",
    "再见",
    "怎么",
    "快点",
    "闭嘴",
    "糟糕",
    "显然",
    "真的",
    "其实",
    "我要",
    "让我",
    "你好",
    "那好",
    "另外",
    "比如",
    "像我",
    "晚安",
    "爪子",
    "时所",
}

BANNED_ENTITY_FRAGMENTS = (
    "因为",
    "所以",
    "如果",
    "但是",
    "然后",
    "他们",
    "她们",
    "我们",
    "你们",
    "自己",
    "一个",
    "一种",
    "没有",
    "不会",
    "发现",
    "看到",
    "事情",
    "今天",
    "昨天",
    "明天",
    "早上",
    "晚上",
    "中午",
)

COMMON_SURNAMES = frozenset(
    "赵钱孙李周吴郑王冯陈褚卫蒋沈韩杨朱秦尤许何吕施张孔曹严华金魏陶姜"
    "戚谢邹喻柏水窦章云苏潘葛奚范彭郎鲁韦昌马苗凤花方俞任袁柳鲍史唐费雷薛伍贺"
    "倪汤滕殷罗毕郝安常傅皮卞齐康伍余元顾孟平黄和穆萧尹姚邵汪祁毛禹狄米贝臧"
    "戴成宋庞熊舒屈项祝董梁杜阮蓝闵席季贾路娄江童颜郭梅盛林钟徐高蔡田胡凌霍万柯卢"
    "丁邓洪包左石崔陆龚程邱邢易侯白叶刘龙田段武夏谭温古于文曾冷莫赖尚聂连严宣查"
)
COMPOUND_SURNAMES = frozenset(
    (
        "欧阳",
        "司马",
        "上官",
        "诸葛",
        "东方",
        "皇甫",
        "令狐",
        "公孙",
        "司徒",
        "慕容",
        "长孙",
        "端木",
        "独孤",
        "闻人",
        "尉迟",
        "南宫",
        "宇文",
        "申屠",
        "夏侯",
        "百里",
    )
)
DIALOGUE_NAME_PATTERN = re.compile(
    r"(?:^|[。！？!?，,；;：:\n])\s*([\u4e00-\u9fff]{2,5}?)(?=(?:说(?:道)?|问(?:道)?|回答|喊道|答道)[：:，,“「])"
)
NARRATIVE_NAME_PATTERN = re.compile(
    r"(?:^|[，,；;：:\n])\s*([\u4e00-\u9fff]{3,4}?)(?=走进|走出|来到|转身|抬头|放下|拿起|站起|坐下|回头)"
)

BAD_NAME_ENDINGS = ("说", "问", "看", "听", "走", "来", "去", "道", "把", "和", "跟", "在", "是")

GENERIC_ROLE_WORDS = {"孩子", "男孩", "女孩", "妈妈", "爸爸", "女人", "男人", "老人", "人们", "大家"}

LOCATION_SPLIT_MARKERS = ("家住", "住在", "在", "到", "从", "往", "向", "进", "出", "只见", "当")

NOISY_NAME_PREFIXES = (
    "我叫",
    "我是",
    "叫阿",
    "叫",
    "长阿",
    "让",
    "我要",
    "让我",
    "交给",
    "伙伴",
    "像我",
    "比如",
)

NOISY_NAME_SUFFIXES = ("就是", "来了", "说道", "说", "问道", "问")

MENTOR_TITLE_MARKERS = ("教授", "老师", "导师")

MENTOR_ACTION_HINTS = ("上课", "教", "教学", "指导", "教导", "训练", "罚", "训", "批评", "告诉", "建议")


@dataclass(slots=True)
class EntityLexicon:
    persons: set[str]
    person_frequency: dict[str, int]
    strong_persons: set[str]
    titled_persons: set[str]
    aliases: dict[str, str] = field(default_factory=dict)
    mention_pattern: re.Pattern[str] | None = field(init=False, repr=False)

    def __post_init__(self) -> None:
        names = sorted(self.persons | self.aliases.keys(), key=lambda name: (-len(name), name))
        self.mention_pattern = re.compile("|".join(map(re.escape, names))) if names else None


def _build_entity_lexicon(text: str, aliases: list[dict[str, str]] | None = None) -> EntityLexicon:
    frequency = Counter()
    context_hits = Counter()
    strong_candidates: set[str] = set()
    titled_candidates: set[str] = set()

    for sentence in re.split(r"[。！？!?]\s*", text):
        if not sentence:
            continue
        candidates = _raw_person_candidates(sentence)
        sentence_strong_candidates: set[str] = set()
        for candidate in _titled_person_candidates(sentence):
            normalized = _normalize_person_candidate(candidate)
            if normalized:
                titled_candidates.add(normalized)
        for candidate in _strong_person_candidates(sentence):
            normalized = _normalize_person_candidate(candidate)
            if normalized:
                strong_candidates.add(normalized)
                sentence_strong_candidates.add(normalized)
        for candidate in candidates:
            normalized = _normalize_person_candidate(candidate)
            if not normalized:
                continue
            frequency[normalized] += 1
            if _has_person_like_context(sentence, candidate, normalized, sentence_strong_candidates):
                context_hits[normalized] += 1
        for candidate in NARRATIVE_NAME_PATTERN.findall(sentence):
            name = _normalize_person_candidate(candidate)
            if len(name) in (3, 4) and _has_common_surname(name):
                frequency[name] += 1
                context_hits[name] += 1

    persons = {
        candidate
        for candidate, count in frequency.items()
        if _should_keep_person_candidate(
            candidate,
            count=count,
            context_hit_count=context_hits[candidate],
            strong_candidates=strong_candidates,
        )
    }
    alias_targets: dict[str, set[str]] = defaultdict(set)
    for entry in aliases if isinstance(aliases, list) else ():
        if not isinstance(entry, dict):
            continue
        alias = normalize_name_dots(str(entry.get("alias") or "").strip())
        canonical = normalize_name_dots(str(entry.get("canonical") or "").strip())
        if alias and canonical:
            alias_targets[alias].add(canonical)
    alias_names = {alias: next(iter(targets)) for alias, targets in alias_targets.items() if len(targets) == 1}
    persons.update(strong_candidates)
    persons.update(alias_names.values())
    return EntityLexicon(
        persons=persons,
        person_frequency=dict(frequency),
        strong_persons=strong_candidates,
        titled_persons=titled_candidates,
        aliases=alias_names,
    )


def _extract_metadata(text: str, *, keywords: list[str], lexicon: EntityLexicon) -> dict[str, list[str]]:
    return {
        "persons": _extract_persons(text, lexicon)[:8],
        "locations": _extract_pattern_values(text, LOCATION_HINT_PATTERN)[:8],
        "events": _extract_pattern_values(text, EVENT_HINT_PATTERN)[:8],
        "objects": _extract_pattern_values(text, OBJECT_HINT_PATTERN)[:8],
        "aliases": _extract_aliases(text, lexicon)[:8],
        "keywords": keywords,
    }


def _extract_persons(text: str, lexicon: EntityLexicon) -> list[str]:
    persons = []
    seen: set[str] = set()

    for candidate in _strong_person_candidates(text):
        normalized = _normalize_person_candidate(candidate)
        normalized = lexicon.aliases.get(normalized, normalized)
        if not normalized:
            continue
        if normalized in seen:
            continue
        seen.add(normalized)
        persons.append(normalized)

    if lexicon.mention_pattern is not None:
        for match in lexicon.mention_pattern.finditer(normalize_name_dots(text)):
            name = match.group()
            canonical = lexicon.aliases.get(name, name)
            if canonical not in seen:
                seen.add(canonical)
                persons.append(canonical)
    return persons


def _raw_person_candidates(text: str) -> list[str]:
    candidates = []
    candidates.extend(CN_NAME_PATTERN.findall(text))
    candidates.extend(EN_NAME_PATTERN.findall(text))
    candidates.extend(DOTTED_NAME_PATTERN.findall(text))
    return candidates


def _strong_person_candidates(text: str) -> list[str]:
    candidates = []
    candidates.extend(match[0] for match in TITLED_NAME_PATTERN.findall(text))
    candidates.extend(INTRO_NAME_PATTERN.findall(text))
    candidates.extend(DOTTED_NAME_PATTERN.findall(text))
    candidates.extend(DIALOGUE_NAME_PATTERN.findall(text))
    return candidates


def _titled_person_candidates(text: str) -> list[str]:
    return [match[0] for match in TITLED_NAME_PATTERN.findall(text)]


def _normalize_person_candidate(value: str) -> str:
    value = normalize_name_dots(value)
    value = re.sub(r"[^\u4e00-\u9fffA-Za-z·]+", "", value).strip()
    for prefix in NOISY_NAME_PREFIXES:
        if value.startswith(prefix) and len(value) > len(prefix) + 1:
            value = value[len(prefix) :]
            break
    for suffix in NOISY_NAME_SUFFIXES:
        if value.endswith(suffix) and len(value) > len(suffix) + 1:
            value = value[: -len(suffix)]
            break
    value = re.split(
        r"(先生|太太|夫人|教授|小姐|同学|女士|说道|说|问道|问|回答|看着|看|听到|来到|走到|在)", value, maxsplit=1
    )[0]
    if len(value) < 2:
        return ""
    if value in STOPWORDS or value in GENERIC_ROLE_WORDS or value in NON_NAME_WORDS:
        return ""
    if value.endswith(("谨上", "著", "编", "差", "小", "先", "本", "都", "拿", "捡", "巨")):
        return ""
    if any(fragment in value for fragment in BANNED_ENTITY_FRAGMENTS):
        return ""
    if value.endswith(BAD_NAME_ENDINGS):
        return ""
    if value.endswith(("吗", "吧", "了", "想", "又", "着", "时", "后", "中")):
        return ""
    if value.startswith(("叫", "说", "想", "问", "看", "听", "来", "走", "低", "立", "顿")):
        return ""
    if value.isdigit():
        return ""
    if "·" in value:
        return value if re.fullmatch(DOTTED_NAME_BODY, value) else ""
    if all("\u4e00" <= char <= "\u9fff" for char in value):
        return value if 2 <= len(value) <= 5 else ""
    return value


def _has_person_like_context(
    sentence: str,
    raw_candidate: str,
    normalized_candidate: str,
    sentence_strong_candidates: set[str],
) -> bool:
    if normalized_candidate in sentence_strong_candidates or "·" in normalized_candidate:
        return True

    for strong_candidate in sentence_strong_candidates:
        if normalized_candidate and normalized_candidate in strong_candidate:
            return True

    for match in re.finditer(re.escape(raw_candidate), sentence):
        start, end = match.span()
        window = sentence[max(0, start - 4) : min(len(sentence), end + 4)]
        if NAME_CONTEXT_PATTERN.search(window):
            return True
    return False


def _should_keep_person_candidate(
    candidate: str,
    *,
    count: int,
    context_hit_count: int,
    strong_candidates: set[str],
) -> bool:
    if candidate in strong_candidates or "·" in candidate:
        return True
    if context_hit_count <= 0:
        return False
    if _looks_like_high_confidence_person(candidate):
        return count >= MIN_PERSON_FREQUENCY
    if all("\u4e00" <= char <= "\u9fff" for char in candidate) and len(candidate) == 2:
        return count >= 3
    return count >= max(MIN_PERSON_FREQUENCY + 1, 3)


def _extract_pattern_values(text: str, pattern: re.Pattern[str]) -> list[str]:
    values = []
    seen: set[str] = set()
    for match in pattern.findall(text):
        value = _clean_pattern_value(match)
        if not value or value in seen:
            continue
        seen.add(value)
        values.append(value)
    return values


def _clean_pattern_value(value: str) -> str:
    value = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]+", "", value).strip()
    if len(value) < 2:
        return ""
    for marker in LOCATION_SPLIT_MARKERS:
        if marker in value and len(value) > len(marker):
            value = value.split(marker)[-1]
    if any(fragment in value for fragment in BANNED_ENTITY_FRAGMENTS):
        return ""
    if value in STOPWORDS:
        return ""
    if len(value) > 8 and all("\u4e00" <= char <= "\u9fff" for char in value):
        return ""
    return value


def _extract_aliases(text: str, lexicon: EntityLexicon) -> list[str]:
    aliases = []
    seen: set[str] = set()
    for sentence in re.split(r"[。！？!?]\s*", text):
        if not sentence or not ALIAS_CONNECTOR_PATTERN.search(sentence):
            continue
        for candidate in _extract_persons(sentence, lexicon):
            if candidate in seen:
                continue
            seen.add(candidate)
            aliases.append(candidate)
    return aliases


def _build_relations(
    chunks: list[ChunkArtifact],
    source_lexicons: dict[str, EntityLexicon] | None = None,
) -> list[RelationArtifact]:
    grouped: dict[tuple[str, str, str, str, str], list[str]] = defaultdict(list)
    relation_meta: dict[tuple[str, str, str, str, str], tuple[str, str, str, str, str, float]] = {}
    doc_lexicons = _build_relation_lexicons(chunks, source_lexicons or {})

    for chunk in chunks:
        relation_labels = chunk.metadata.setdefault("relations", [])
        lexicon = doc_lexicons.get(chunk.doc_id)
        relation_text = normalize_name_dots(chunk.text)
        if lexicon and lexicon.aliases and lexicon.mention_pattern is not None:
            aliases = lexicon.aliases
            relation_text = lexicon.mention_pattern.sub(
                lambda match, aliases=aliases: aliases.get(match.group(), match.group()), relation_text
            )
        for sentence in re.split(r"[。！？!?]\s*", relation_text):
            if not sentence:
                continue
            relation_type, confidence = _infer_relation(sentence)
            if not relation_type:
                continue
            sentence_persons = _relation_sentence_persons(sentence, chunk.metadata.get("persons", []), lexicon)
            pairs = _relation_pairs(sentence, sentence_persons, relation_type, lexicon=lexicon)
            if not pairs:
                continue
            for person_a, person_b in pairs:
                first, second = sorted((person_a, person_b))
                key = (
                    chunk.doc_id,
                    chunk.chapter_id,
                    first,
                    second,
                    relation_type,
                )
                grouped[key].append(chunk.chunk_id)
                relation_meta[key] = (
                    chunk.source_path,
                    chunk.doc_name,
                    chunk.corpus_name,
                    person_a,
                    person_b,
                    confidence,
                )
                label = f"{person_a}-{person_b}:{relation_type}"
                if label not in relation_labels:
                    relation_labels.append(label)
        for relation in chunk.metadata.get("llm_relations", []) or []:
            person_a = str(relation.get("person_a", "")).strip()
            person_b = str(relation.get("person_b", "")).strip()
            relation_type = str(relation.get("relation_type", "")).strip()
            if not person_a or not person_b or not relation_type or person_a == person_b:
                continue
            first, second = sorted((person_a, person_b))
            key = (
                chunk.doc_id,
                chunk.chapter_id,
                first,
                second,
                relation_type,
            )
            grouped[key].append(chunk.chunk_id)
            relation_meta[key] = (
                chunk.source_path,
                chunk.doc_name,
                chunk.corpus_name,
                person_a,
                person_b,
                float(relation.get("confidence", 0.72) or 0.72),
            )
            label = f"{person_a}-{person_b}:{relation_type}"
            if label not in relation_labels:
                relation_labels.append(label)

    relations: list[RelationArtifact] = []
    for key, evidence_chunk_ids in grouped.items():
        doc_id, chapter_id, person_a, person_b, relation_type = key
        source_path, doc_name, corpus_name, left_name, right_name, confidence = relation_meta[key]
        relation_id = _stable_id(
            "rel",
            doc_id,
            chapter_id,
            person_a,
            person_b,
            relation_type,
        )
        relations.append(
            RelationArtifact(
                relation_id=relation_id,
                doc_id=doc_id,
                chapter_id=chapter_id,
                source_path=source_path,
                doc_name=doc_name,
                corpus_name=corpus_name,
                person_a=left_name,
                person_b=right_name,
                relation_type=relation_type,
                evidence_chunk_ids=sorted(set(evidence_chunk_ids)),
                confidence=confidence,
                metadata={"evidence_count": len(set(evidence_chunk_ids))},
            )
        )

    relations.sort(key=lambda item: (-item.confidence, item.person_a, item.person_b))
    return relations


def _infer_relation(text: str) -> tuple[str | None, float]:
    for relation_type, pattern in RELATION_PATTERNS:
        match = pattern.search(text)
        if not match:
            continue
        confidence = 0.78
        if len(re.sub(r"\s+", "", text)) <= 40:
            confidence += 0.05
        return relation_type, min(confidence, 0.9)
    return None, 0.0


def _build_relation_lexicons(
    chunks: list[ChunkArtifact],
    source_lexicons: dict[str, EntityLexicon],
) -> dict[str, EntityLexicon]:
    per_doc_counter: dict[str, Counter[str]] = defaultdict(Counter)
    per_doc_strong: dict[str, set[str]] = defaultdict(set)
    per_doc_titled: dict[str, set[str]] = defaultdict(set)

    for chunk in chunks:
        for person in chunk.metadata.get("persons", []):
            per_doc_counter[chunk.doc_id][person] += 1
        for person in chunk.metadata.get("chapter_persons", []):
            per_doc_counter[chunk.doc_id][person] += 1
        for person in chunk.metadata.get("persons", [])[:3]:
            if _looks_like_high_confidence_person(person):
                per_doc_strong[chunk.doc_id].add(person)
        for candidate in _titled_person_candidates(chunk.text):
            normalized = _normalize_person_candidate(candidate)
            if normalized:
                per_doc_titled[chunk.doc_id].add(normalized)

    lexicons: dict[str, EntityLexicon] = {}
    for doc_id, counter in per_doc_counter.items():
        strong_persons = per_doc_strong.get(doc_id, set())
        titled_persons = per_doc_titled.get(doc_id, set())
        source = source_lexicons.get(doc_id)
        aliases = source.aliases if source else {}
        if source:
            strong_persons.update(source.strong_persons)
            strong_persons.update(aliases.values())
            titled_persons.update(source.titled_persons)
        persons = {
            person
            for person, count in counter.items()
            if count >= MIN_RELATION_PERSON_FREQUENCY or person in strong_persons
        }
        persons.update(strong_persons)
        lexicons[doc_id] = EntityLexicon(
            persons=persons,
            person_frequency=dict(counter),
            strong_persons=strong_persons,
            titled_persons=titled_persons,
            aliases=aliases,
        )
    return lexicons


def _relation_sentence_persons(
    sentence: str,
    chunk_persons: list[str],
    lexicon: EntityLexicon | None,
) -> list[str]:
    if lexicon is None:
        return []

    candidates = _extract_persons(sentence, lexicon)
    if not candidates:
        candidates = _persons_in_sentence(sentence, chunk_persons)

    filtered = []
    seen: set[str] = set()
    for person in candidates:
        if person in seen:
            continue
        if not _is_relation_ready_person(person, lexicon):
            continue
        seen.add(person)
        filtered.append(person)
    return filtered


def _persons_in_sentence(sentence: str, persons: list[str]) -> list[str]:
    hits = []
    seen: set[str] = set()
    for person in persons:
        if person in sentence and person not in seen:
            seen.add(person)
            hits.append(person)
    return hits


def _relation_pairs(
    sentence: str,
    persons: list[str],
    relation_type: str,
    lexicon: EntityLexicon | None = None,
) -> list[tuple[str, str]]:
    if len(persons) < 2:
        return []

    max_gap = 32 if relation_type in {"mentor", "helper", "enemy"} else 40
    pairs = []
    for left, right in _pairwise(persons[:4]):
        if not _is_relation_pair_valid(sentence, left, right, relation_type, max_gap=max_gap, lexicon=lexicon):
            continue
        pairs.append((left, right))
    return pairs


def _pairwise(values: list[str]) -> list[tuple[str, str]]:
    pairs = []
    for index, left in enumerate(values):
        for right in values[index + 1 :]:
            if left == right:
                continue
            pairs.append((left, right))
    return pairs


def _is_relation_ready_person(person: str, lexicon: EntityLexicon) -> bool:
    if person not in lexicon.persons:
        return False
    if len(person) > 12 or len(person) < 2:
        return False
    if person in STOPWORDS or person in GENERIC_ROLE_WORDS or person in NON_NAME_WORDS:
        return False
    if any(fragment in person for fragment in BANNED_ENTITY_FRAGMENTS):
        return False
    if person not in lexicon.strong_persons and not _looks_like_high_confidence_person(person):
        count = lexicon.person_frequency.get(person, 0)
        if count < MIN_RELATION_PERSON_FREQUENCY:
            return False
    return True


def _looks_like_high_confidence_person(person: str) -> bool:
    if not person:
        return False
    if person in STOPWORDS or person in GENERIC_ROLE_WORDS or person in NON_NAME_WORDS:
        return False
    if person.endswith(BAD_NAME_ENDINGS):
        return False
    if re.fullmatch(DOTTED_NAME_BODY, person):
        return True
    if all("\u4e00" <= char <= "\u9fff" for char in person):
        if len(person) == 2:
            return True
        return len(person) in (3, 4) and _has_common_surname(person)
    return bool(re.fullmatch(r"[A-Z][a-z]{1,20}(?:\s+[A-Z][a-z]{1,20})?", person))


def _has_common_surname(person: str) -> bool:
    return person[:2] in COMPOUND_SURNAMES or person[0] in COMMON_SURNAMES


def _is_relation_pair_valid(
    sentence: str,
    left: str,
    right: str,
    relation_type: str,
    *,
    max_gap: int,
    lexicon: EntityLexicon | None = None,
) -> bool:
    if left == right:
        return False
    if left in right or right in left:
        return False

    left_index = sentence.find(left)
    right_index = sentence.find(right)
    if left_index < 0 or right_index < 0:
        return False

    gap = abs(right_index - left_index)
    if gap > max_gap:
        return False

    between_start = min(left_index, right_index) + len(left)
    between_end = max(left_index, right_index)
    between = sentence[between_start:between_end]
    if len(re.sub(r"\s+", "", between)) > max_gap:
        return False

    trigger_spans = _relation_trigger_spans(sentence, relation_type)
    if not trigger_spans:
        return False

    pair_start = min(left_index, right_index)
    pair_end = max(left_index + len(left), right_index + len(right))
    if not any(
        _trigger_is_close_to_pair(pair_start, pair_end, trigger_start, trigger_end)
        for trigger_start, trigger_end in trigger_spans
    ):
        return False

    if relation_type == "mentor":
        left_has_mentor_title = _has_title_near_person(sentence, left, MENTOR_TITLE_MARKERS)
        right_has_mentor_title = _has_title_near_person(sentence, right, MENTOR_TITLE_MARKERS)
        if not (left_has_mentor_title or right_has_mentor_title):
            return False
        if left_has_mentor_title and right_has_mentor_title:
            return False
        if not any(hint in sentence for hint in MENTOR_ACTION_HINTS):
            return False
        titled_person = left if left_has_mentor_title else right
        other_person = right if titled_person == left else left
        titled_index = sentence.find(titled_person)
        if titled_index < 0:
            return False
        if not _person_has_mention_after_index(sentence, other_person, titled_index):
            return False
        if _person_distance_to_nearest_trigger(sentence, other_person, trigger_spans) > 12:
            return False
        if lexicon is not None and other_person in lexicon.titled_persons:
            return False

    return True


def _relation_trigger_spans(sentence: str, relation_type: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for key, pattern in RELATION_PATTERNS:
        if key != relation_type:
            continue
        spans.extend(match.span() for match in pattern.finditer(sentence))
    return spans


def _trigger_is_close_to_pair(
    pair_start: int,
    pair_end: int,
    trigger_start: int,
    trigger_end: int,
) -> bool:
    if trigger_start <= pair_end and trigger_end >= pair_start:
        return True
    if abs(trigger_start - pair_end) <= 8:
        return True
    return abs(pair_start - trigger_end) <= 8


def _has_title_near_person(sentence: str, person: str, titles: tuple[str, ...]) -> bool:
    for match in re.finditer(re.escape(person), sentence):
        start, end = match.span()
        window = sentence[max(0, start - 2) : min(len(sentence), end + 3)]
        if any(title in window for title in titles):
            return True
    return False


def _person_distance_to_nearest_trigger(
    sentence: str,
    person: str,
    trigger_spans: list[tuple[int, int]],
) -> int:
    positions = [match.span() for match in re.finditer(re.escape(person), sentence)]
    if not positions or not trigger_spans:
        return 10**9

    min_distance = 10**9
    for person_start, person_end in positions:
        for trigger_start, trigger_end in trigger_spans:
            if trigger_start <= person_end and trigger_end >= person_start:
                return 0
            min_distance = min(
                min_distance,
                abs(trigger_start - person_end),
                abs(person_start - trigger_end),
            )
    return min_distance


def _person_has_mention_after_index(sentence: str, person: str, start_index: int) -> bool:
    return any(match.start() >= start_index for match in re.finditer(re.escape(person), sentence))


def _extract_keywords(text: str, *, limit: int) -> list[str]:
    tokens = [token for token in TOKEN_PATTERN.findall(text) if len(token.strip()) >= 2]
    if not tokens:
        return []

    frequencies = Counter(token.lower() for token in tokens)
    ranked = sorted(
        frequencies.items(),
        key=lambda item: (-item[1], -len(item[0]), item[0]),
    )
    return [token for token, _ in ranked[:limit]]


def _build_summary(text: str, *, limit: int) -> str:
    normalized = re.sub(r"\s+", " ", text).strip()
    if len(normalized) <= limit:
        return normalized

    sentences = re.split(r"(?<=[。！？!?])", normalized)
    summary: list[str] = []
    total = 0
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        next_total = total + len(sentence)
        if summary and next_total > limit:
            break
        summary.append(sentence)
        total = next_total
        if total >= limit:
            break
    if summary:
        return "".join(summary)[:limit].strip()
    return normalized[:limit].strip()
