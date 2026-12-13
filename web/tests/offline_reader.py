"""Launch the real local server in a throwaway workspace, with two offline model adapters."""

from __future__ import annotations

import json
import os
import sys
import unicodedata
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
QUOTE = unicodedata.normalize("NFKC", "林岚点亮了渡口的灯，是为了让夜航的渔船看清回港的路。")


class OfflineEmbeddings:
    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        return [float(term in text) for term in ("渡口", "灯", "林岚", "渔船", "信封", "港口")] + [0.1]


def create(*, messages, **kwargs):
    request = messages[1]["content"].split("[User Question]\n")[-1].split("\n\n")[0]
    if "模拟超时" in request:
        raise TimeoutError("provider-params-must-not-leak")
    if "等待取消" in request:
        Event().wait(1.2)
    if "模拟坏格式" in request:
        content = "invalid"
    else:
        target = next((i for i, passage in enumerate(messages.evidence_texts, 1) if QUOTE in passage), None)
        if target is None:
            raise AssertionError("Real retrieval did not contain the target statement")
        answer = "林岚点灯是为夜航的渔船指路，让它们在雾中看清回港的航线。"
        content = json.dumps(
            {
                "answer": answer,
                "is_related": True,
                "reason": "原文说明了点灯的目的。",
                "evidence_quotes": [QUOTE],
                "evidence_claims": [{"claim": answer, "quote": QUOTE, "evidence_id": f"E{target}"}],
            },
            ensure_ascii=False,
        )
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def main():
    sys.path.insert(0, str(ROOT))
    import env_loader

    with TemporaryDirectory(prefix="storyrag-browser-test-") as tmp:
        env_loader.PROJECT_ROOT = Path(tmp)
        for key in list(os.environ):
            if key.startswith(("RAG_", "STORYRAG_", "DEEPSEEK_", "SILICONFLOW_")):
                del os.environ[key]
        os.environ.update(
            ANONYMIZED_TELEMETRY="False",
            HF_HUB_OFFLINE="1",
            RAG_QUERY_PREPROCESS_USE_DEEPSEEK="false",
            DEEPSEEK_API_KEY="offline",
            SILICONFLOW_API_KEY="offline",
            DEEPSEEK_API_BASE="http://127.0.0.1:1",
            SILICONFLOW_API_BASE="http://127.0.0.1:1",
        )
        from core.config import CHROMA_DB_DIR, DOC_DIR, PROCESSED_DIR
        from knowledge_base import service
        from qa import service as qa
        from retrieval import vectorstore
        from run_web import serve

        assert all(
            Path(path).resolve().is_relative_to(Path(tmp).resolve()) for path in (DOC_DIR, PROCESSED_DIR, CHROMA_DB_DIR)
        )
        service.get_embedding_model = vectorstore.get_embedding_model = lambda **_: OfflineEmbeddings()
        qa.require_app_client = lambda: SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        serve(on_ready=lambda url: print(url, flush=True))


if __name__ == "__main__":
    main()
