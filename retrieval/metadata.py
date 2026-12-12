from __future__ import annotations

from collections.abc import Iterable

LIST_SEPARATOR = " | "
LIST_LIKE_METADATA_KEYS = (
    "persons",
    "locations",
    "events",
    "objects",
    "aliases",
    "keywords",
    "chapter_persons",
    "chapter_locations",
    "chapter_events",
    "chapter_objects",
    "chapter_keywords",
    "relation_persons",
    "relation_types",
    "hit_keywords",
    "hit_entities",
    "query_keywords",
    "target_roles",
    "female_characters",
    "male_characters",
    "important_relationships",
    "source_chunk_ids",
    "role_relation_types",
    "retrieval_sources",
)


def metadata_list(metadata: dict, key: str) -> list[str]:
    return coerce_string_list(metadata.get(key))


def verified_expansion_bounds(body: str, parts: list[tuple[dict, str]]) -> dict[str, int]:
    """Retain expanded coordinates only if the actual joined text proves every source offset."""
    if not parts:
        return {}
    section = tuple(parts[0][0].get(k) for k in ("corpus_name", "doc_id", "chapter_id"))
    start = parts[0][0].get("char_start")
    if not all(section) or not isinstance(start, int) or start < 0:
        return {}
    cursor = start
    for meta, text in parts:
        left, right = meta.get("char_start"), meta.get("char_end")
        if (
            tuple(meta.get(k) for k in ("corpus_name", "doc_id", "chapter_id")) != section
            or meta.get("is_synthetic_role_index")
            or not isinstance(left, int)
            or not isinstance(right, int)
            or not start <= left <= cursor
            or right - left != len(text)
            or body[left - start : right - start] != text
        ):
            return {}
        cursor = max(cursor, right)
    return {"expanded_char_start": start, "expanded_char_end": cursor} if cursor - start == len(body) else {}


def coerce_string_list(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return []
        parts = raw.split(LIST_SEPARATOR) if LIST_SEPARATOR in raw else [raw]
        return _dedupe_strings(parts)
    if isinstance(value, (list, tuple, set)):
        return _dedupe_strings(value)
    if isinstance(value, Iterable) and not isinstance(value, (bytes, bytearray, dict)):
        return _dedupe_strings(value)
    cleaned = str(value).strip()
    return [cleaned] if cleaned else []


def restore_runtime_metadata(metadata: dict) -> dict:
    restored = metadata.copy()
    for key in LIST_LIKE_METADATA_KEYS:
        if key in metadata:
            restored[key] = coerce_string_list(metadata[key])
    return restored


def _dedupe_strings(values: Iterable[object]) -> list[str]:
    items: list[str] = []
    seen: set[str] = set()
    for value in values:
        cleaned = str(value).strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        items.append(cleaned)
    return items
