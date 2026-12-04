from __future__ import annotations

import hashlib

NAME_DOTS = "·•・"
_NAME_DOT_TRANSLATION = str.maketrans({dot: "·" for dot in NAME_DOTS})
_NAME_PART = r"(?:[\u4e00-\u9fff]{1,8}|[A-Za-z]{1,12})"
DOTTED_NAME_BODY = rf"{_NAME_PART}(?:[{NAME_DOTS}]{_NAME_PART})+"


def normalize_name_dots(text: str) -> str:
    return text.translate(_NAME_DOT_TRANSLATION)


def sha1_hex(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def stable_id(prefix: str, *parts: str, separator: str = "||") -> str:
    return f"{prefix}_{sha1_hex(separator.join(parts))[:24]}"


def append_without_overlap(
    left: str,
    right: str,
    *,
    min_overlap: int,
    max_scan: int = 300,
    remove_contained: bool = False,
) -> str:
    left = str(left or "").strip()
    right = str(right or "").strip()
    if not left:
        return right
    if not right:
        return left
    max_overlap = min(len(left), len(right), max_scan)
    if remove_contained:
        if right in left:
            return left
        if left in right:
            return right
        min_overlap = min(min_overlap, max(1, max_overlap))
    for size in range(max_overlap, min_overlap - 1, -1):
        if left[-size:] == right[:size]:
            return left + right[size:]
    return left + "\n" + right
