"""Reading limits are applied to each retrieval route, including expanded neighbors."""

from __future__ import annotations

import json
from hashlib import sha256


def reading_limit(scope: dict | None) -> tuple[int, int] | None:
    if not scope or scope.get("through") is None:
        return None
    last = scope["through"]
    if (
        len(scope.get("corpora") or []) != 1
        or not isinstance(last, dict)
        or type(last.get("volume_index")) is not int
        or last["volume_index"] < 1
        or type(last.get("chapter_index")) is not int
        or last["chapter_index"] < 0
    ):
        raise ValueError("按章限制需要选择一本书、有效的卷和章节。")
    return last["volume_index"], last["chapter_index"]


def scope_tag(scope: dict) -> str:
    return sha256(json.dumps(scope, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def limit_filter(scope: dict | None) -> dict:
    if not (limit := reading_limit(scope)):
        return {}
    volume, chapter = limit
    if scope and (documents := scope["through"].get("documents")):
        target = {"$and": [{"doc_id": documents[-1]}, {"chapter_index": {"$lte": chapter}}]}
        included = {"$or": [{"doc_id": {"$in": documents[:-1]}}, target]} if len(documents) > 1 else target
        return {"$and": [{"chapter_index": {"$gte": 0}}, included]}
    return {
        "$and": [
            {"chapter_index": {"$gte": 0}},
            {"volume_index": {"$gte": 1}},
            {
                "$or": [
                    {"volume_index": {"$lt": volume}},
                    {"$and": [{"volume_index": volume}, {"chapter_index": {"$lte": chapter}}]},
                ]
            },
        ]
    }


def in_scope(metadata: dict, scope: dict | None) -> bool:
    if not scope:
        return True
    limit = reading_limit(scope)
    name = metadata.get("corpus_name")
    if scope.get("corpora") and name not in scope["corpora"]:
        return False
    selected = (scope.get("volumes") or {}).get(name)
    if not selected and not limit:
        return True
    try:
        if limit and (documents := scope["through"].get("documents")):
            chapter = int(metadata["chapter_index"])
            doc_id = metadata.get("doc_id")
            return (
                not metadata.get("is_synthetic_role_index")
                and chapter >= 0
                and (doc_id in documents[:-1] or (doc_id == documents[-1] and chapter <= limit[1]))
            )
        volume = int(metadata["volume_index"])
        if selected and volume not in {int(index) for index in selected}:
            return False
        if limit:
            chapter = int(metadata["chapter_index"])
            return (
                not metadata.get("is_synthetic_role_index")
                and volume > 0
                and chapter >= 0
                and (volume, chapter) <= limit
            )
    except (KeyError, TypeError, ValueError):
        return False
    return True
