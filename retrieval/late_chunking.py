from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from functools import lru_cache
from pathlib import Path
from threading import Event

from core import get_logger, raise_if_cancelled
from preprocessing.schema import ChapterArtifact, ChunkArtifact

logger = get_logger(__name__)


@lru_cache(maxsize=1)
def _load_runtime(model: str, device: str, cache_dir: str | None):
    # 可选依赖只在启用 late chunking 后导入，查询复用已加载的模型。
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("Late chunking 需要安装可选依赖：pip install -e '.[late-chunking]'") from exc

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model, use_fast=True, local_files_only=True, cache_dir=cache_dir,
        )
        encoder = AutoModel.from_pretrained(model, local_files_only=True, cache_dir=cache_dir)
    except OSError as exc:
        raise RuntimeError(f"本地未找到 late chunking 模型 {model} 的完整缓存，请先下载模型权重。") from exc
    if not tokenizer.is_fast:
        raise ValueError("Late chunking 需要支持字符 offset_mapping 的 fast tokenizer。")
    encoder.eval()
    encoder.to(device)
    return tokenizer, encoder, torch


class LateChunkingEmbeddings:
    def __init__(
        self,
        model: str,
        window_tokens: int = 7000,
        overlap_tokens: int = 500,
        device: str = "cpu",
        cancel_event: Event | None = None,
        cache_dir: str | Path | None = None,
    ) -> None:
        if window_tokens <= 0 or not 0 <= overlap_tokens < window_tokens:
            raise ValueError("Late chunking 窗口必须为正数，重叠 token 数必须小于窗口。")
        self.model = model
        self.window_tokens = window_tokens
        self.overlap_tokens = overlap_tokens
        self.device = device
        self.cancel_event = cancel_event
        self.cache_dir = str(cache_dir) if cache_dir is not None else None
        self._tokenizer = None
        self._encoder = None
        self._torch = None
        self._special_template = None

    def _ensure_loaded(self) -> int:
        raise_if_cancelled(self.cancel_event)
        if self._tokenizer is None:
            self._tokenizer, self._encoder, self._torch = _load_runtime(self.model, self.device, self.cache_dir)
        tokenizer_limit = getattr(self._tokenizer, "model_max_length", None)
        model_limit = getattr(self._encoder.config, "max_position_embeddings", None)
        limits = [value for value in (tokenizer_limit, model_limit) if isinstance(value, int) and value < 1_000_000]
        if limits and self.window_tokens > min(limits):
            raise ValueError(f"Late chunking 窗口 {self.window_tokens} 超过模型 token 上限 {min(limits)}。")
        if self._special_template is None:
            # 使用公开接口缓存单序列 special 模板，并从同一模板计算窗口实际容量。
            self._special_template = self._tokenizer(
                "a", add_special_tokens=True, truncation=False, return_special_tokens_mask=True,
            )
        capacity = self.window_tokens - sum(self._special_template["special_tokens_mask"])
        if capacity <= self.overlap_tokens:
            raise ValueError("扣除 special tokens 后，late chunking 窗口必须大于重叠 token 数。")
        return capacity

    def embed_query(self, text: str) -> list[float]:
        # 查询和文档均使用同一模型的 mean pooling，避免混用 CLS 表示。
        return self.embed_documents([text])[0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise_if_cancelled(self.cancel_event)
        if not texts:
            return []
        capacity = self._ensure_loaded()
        vectors: list[list[float]] = []
        for text in texts:
            raise_if_cancelled(self.cancel_event)
            ids = self._tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
            if not ids:
                raise ValueError("Late chunking 不能编码没有 token 的文本。")
            if len(ids) > capacity:
                raise ValueError(f"独立文本含 {len(ids)} 个 token，超过 late chunking 窗口容量 {capacity}。")
            hidden = self._encode_window(ids)
            vectors.append(self._pool(hidden))
        return vectors

    def embed_chunks(
        self,
        chapters: list[ChapterArtifact],
        chunks: list[ChunkArtifact],
    ) -> list[list[float]]:
        raise_if_cancelled(self.cancel_event)
        if not chunks:
            return []
        capacity = self._ensure_loaded()
        by_chapter = {chapter.chapter_id: chapter for chapter in chapters}
        grouped: dict[str, list[tuple[int, ChunkArtifact]]] = {}
        vectors: list[list[float] | None] = [None] * len(chunks)
        for index, chunk in enumerate(chunks):
            raise_if_cancelled(self.cancel_event)
            # 合成角色索引没有正文字符区间，保持独立编码但沿用同一池化方式。
            if chunk.metadata.get("is_synthetic_role_index"):
                vectors[index] = self.embed_documents([chunk.text])[0]
            elif chunk.chapter_id not in by_chapter:
                raise ValueError(f"Chunk {chunk.chunk_id} 缺少章节正文，无法执行 late chunking。")
            else:
                grouped.setdefault(chunk.chapter_id, []).append((index, chunk))

        for chapter_id, members in grouped.items():
            raise_if_cancelled(self.cancel_event)
            chapter = by_chapter[chapter_id]
            char_spans = self._chunk_char_spans(chapter, [chunk for _, chunk in members])
            encoded = self._tokenizer(
                chapter.text, add_special_tokens=False, truncation=False, return_offsets_mapping=True,
            )
            ids = encoded["input_ids"]
            offsets = encoded["offset_mapping"]
            starts = [lo for lo, _ in offsets]
            ends = [hi for _, hi in offsets]
            spans: list[tuple[int, int, int]] = []
            for (index, chunk), (lo, hi) in zip(members, char_spans, strict=False):
                token_lo = bisect_right(ends, lo)
                token_hi = bisect_left(starts, hi)
                if token_lo >= token_hi:
                    raise ValueError(f"Chunk {chunk.chunk_id} 的字符区间内没有可池化的 token。")
                if token_hi - token_lo > capacity:
                    raise ValueError(
                        f"Chunk {chunk.chunk_id} 含 {token_hi - token_lo} 个 token，"
                        f"超过 late chunking 窗口容量 {capacity}；请减小 chunk。"
                    )
                spans.append((index, token_lo, token_hi))
            windows = self._assign_windows(len(ids), spans, capacity)
            logger.info("Late chunking chapter %s: %d chunks in %d windows.", chapter.title, len(members), len(windows))
            for (window_lo, window_hi), window_members in windows.items():
                raise_if_cancelled(self.cancel_event)
                hidden = self._encode_window(ids[window_lo:window_hi])
                for index, token_lo, token_hi in window_members:
                    vectors[index] = self._pool(hidden[token_lo - window_lo : token_hi - window_lo])

        if any(vector is None for vector in vectors):
            raise RuntimeError("Late chunking 未生成所有 chunk 的向量。")
        return [vector for vector in vectors if vector is not None]

    @classmethod
    def _chunk_char_spans(cls, chapter: ChapterArtifact, chunks: list[ChunkArtifact]) -> list[tuple[int, int]]:
        try:
            origin = cls._chapter_origin(chapter, chunks)
            return [(chunk.char_start - origin, chunk.char_end - origin) for chunk in chunks]
        except ValueError:
            pass

        # 旧预处理会删去段间空白，导致 char_start/end 漂移；仅恢复空白差异，不猜测正文内容。
        positions = [index for index, char in enumerate(chapter.text) if not char.isspace()]
        normalized = "".join(chapter.text[index] for index in positions)
        candidates: list[list[tuple[int, int]]] = []
        resolved: dict[int, tuple[int, int]] = {}
        for index, chunk in enumerate(chunks):
            needle = "".join(char for char in chunk.text if not char.isspace())
            matches: list[tuple[int, int]] = []
            position = normalized.find(needle) if needle else -1
            while position >= 0:
                matches.append((positions[position], positions[position + len(needle) - 1] + 1))
                position = normalized.find(needle, position + 1)
            if not matches:
                raise ValueError(f"Chunk {chunk.chunk_id} 正文与字符区间不一致，去空白后仍无法定位。")
            candidates.append(matches)
            if len(matches) == 1:
                resolved[index] = matches[0]
            else:
                legacy = (chunk.char_start - chapter.char_start, chunk.char_end - chapter.char_start)
                if legacy in matches and chapter.text[legacy[0]:legacy[1]] == chunk.text:
                    resolved[index] = legacy

        # 对重复正文，只允许相邻已确定 chunk 的严格顺序约束消除歧义。
        order = sorted(range(len(chunks)), key=lambda index: getattr(chunks[index], "chunk_index", chunks[index].char_start))
        changed = True
        while changed:
            changed = False
            for rank, index in enumerate(order):
                if index in resolved:
                    continue
                left = max((resolved[other][0] for other in order[:rank] if other in resolved), default=-1)
                right = min((resolved[other][0] for other in order[rank + 1:] if other in resolved), default=len(chapter.text))
                matches = [span for span in candidates[index] if left < span[0] < right]
                if len(matches) == 1:
                    resolved[index] = matches[0]
                    changed = True
        if len(resolved) != len(chunks):
            raise ValueError(f"章节 {chapter.chapter_id} 的 chunk 正文去空白后位置不唯一，无法安全池化。")
        if any(resolved[left][0] >= resolved[right][0] for left, right in zip(order, order[1:], strict=False)):
            raise ValueError(f"章节 {chapter.chapter_id} 的 chunk 顺序与正文位置不一致，无法安全池化。")
        return [resolved[index] for index in range(len(chunks))]

    @staticmethod
    def _chapter_origin(chapter: ChapterArtifact, chunks: list[ChunkArtifact]) -> int:
        def matches(origin: int) -> bool:
            for chunk in chunks:
                lo, hi = chunk.char_start - origin, chunk.char_end - origin
                if not 0 <= lo < hi <= len(chapter.text) or chapter.text[lo:hi] != chunk.text:
                    return False
            return True

        if matches(chapter.char_start):
            return chapter.char_start
        # 预处理会 strip 章节正文但保留原始 char_start；用真实 chunk 恢复被裁掉的前导空白。
        first = chunks[0]
        trimmed = chapter.char_end - chapter.char_start - len(chapter.text)
        expected = first.char_start - chapter.char_start
        position = chapter.text.find(first.text, max(0, expected - max(trimmed, 0)))
        origins: list[int] = []
        while 0 <= position <= expected:
            origin = first.char_start - position
            if origin <= chapter.char_start + trimmed and matches(origin):
                origins.append(origin)
            position = chapter.text.find(first.text, position + 1)
        if len(origins) == 1:
            return origins[0]
        raise ValueError(f"章节 {chapter.chapter_id} 的 chunk 正文与字符区间不一致，无法安全池化。")

    def _assign_windows(
        self,
        count: int,
        spans: list[tuple[int, int, int]],
        capacity: int,
    ) -> dict[tuple[int, int], list[tuple[int, int, int]]]:
        regular: list[tuple[int, int]] = []
        start = 0
        while start < count:
            end = min(start + capacity, count)
            regular.append((start, end))
            if end == count:
                break
            start = end - self.overlap_tokens
        assigned: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
        for span in spans:
            _, lo, hi = span
            choices = [window for window in regular if window[0] <= lo and hi <= window[1]]
            if choices:
                window = max(choices, key=lambda pair: min(lo - pair[0], pair[1] - hi))
            else:
                # 固定窗口边界不能截断 chunk；补一个完整覆盖它、尽量两侧均衡的窗口。
                start = max(0, min((lo + hi - capacity) // 2, count - capacity))
                window = (start, min(start + capacity, count))
                regular.append(window)
            assigned.setdefault(window, []).append(span)
        return assigned

    def _encode_window(self, ids: list[int]):
        raise_if_cancelled(self.cancel_event)
        tokenizer, torch = self._tokenizer, self._torch
        # 从公开 tokenizer 接口取得单序列 special 模板，兼容已移除 build_inputs 接口的 transformers 5。
        template = self._special_template
        content_positions = [index for index, special in enumerate(template["special_tokens_mask"]) if not special]
        lo, hi = content_positions[0], content_positions[-1] + 1
        prefix, suffix = template["input_ids"][:lo], template["input_ids"][hi:]
        input_ids = [*prefix, *ids, *suffix]
        keep = [False] * len(prefix) + [True] * len(ids) + [False] * len(suffix)
        inputs = {
            "input_ids": torch.tensor([input_ids], device=self.device),
            "attention_mask": torch.ones((1, len(input_ids)), dtype=torch.long, device=self.device),
        }
        if "token_type_ids" in tokenizer.model_input_names:
            types = template["token_type_ids"]
            inputs["token_type_ids"] = torch.tensor(
                [[*types[:lo], *([types[lo]] * len(ids)), *types[hi:]]], device=self.device,
            )
        with torch.inference_mode():
            hidden = self._encoder(**inputs).last_hidden_state[0]
        raise_if_cancelled(self.cancel_event)
        # 每次只处理一个窗口，无 padding；special 不参与 chunk/query 的 mean pooling。
        return hidden[torch.tensor(keep, device=self.device)].detach().float().cpu()

    @staticmethod
    def _pool(hidden) -> list[float]:
        vector = hidden.mean(dim=0)
        norm = float(vector.norm())
        if not math.isfinite(norm) or norm == 0:
            raise ValueError("Late chunking 生成了无效向量，未写入向量库。")
        return (vector / norm).tolist()
