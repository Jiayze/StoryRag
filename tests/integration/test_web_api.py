"""Exercise the actual ASGI boundary with no external service or production files."""

from __future__ import annotations

import json
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace
from uuid import uuid4

import pytest

import app_services
from llm.schemas import ServiceResponse
from llm.validation import enforce_grounding

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from web_api import library  # noqa: E402
from web_api.app import create_app  # noqa: E402
from web_api.runtime import Runtime  # noqa: E402

HOST = "http://127.0.0.1:46711"
SCOPE = {"book": "雾港来信", "volumes": [], "through": None}
FRASE = "渡口亮起一盏灯。"


def snapshot():
    return {
        "indexed_file_count": 1,
        "source_file_count": 8,
        "vector_chunk_count": 2,
        "doc_dir": "C:/private/documents",
        "corpora": [
            {
                "corpus_name": "雾港来信",
                "document_count": 1,
                "chunk_count": 2,
                "chapter_count": 2,
                "documents": [{"volume_index": 1, "chapter_count": 2, "source_path": "C:/private/book.txt"}],
            }
        ],
        "scope_catalog": {"雾港来信": {"volumes": [{"volume_index": 1, "volume_label": "海雾", "chunk_count": 2}]}},
    }


def answer(**kwargs):
    response = enforce_grounding(
        ServiceResponse(is_related=True, answer=FRASE, reason="引文", evidence_quotes=[FRASE]),
        [FRASE],
        bind_claims=True,
    )
    return {
        "validated_response": response,
        "retrieval_result": SimpleNamespace(route_evidence=[["E1"]]),
        "followup_context_options": [
            {
                "evidence_id": "E1",
                "page_content": FRASE,
                "score": 1.0,
                "has_expanded_context": False,
                "metadata": {
                    "source": "C:/private/book.txt",
                    "doc_name": "A.txt",
                    "corpus_name": "雾港来信",
                    "volume_index": 1,
                    "chapter_index": 0,
                },
            }
        ],
    }


def authenticate(client, code):
    response = client.post("/api/launch", json={"code": code})
    assert response.status_code == 200, response.text
    return "Bearer " + response.json()["token"]


@pytest.fixture
def reader(monkeypatch, tmp_path):
    monkeypatch.setattr(library, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(app_services, "load_workspace_snapshot", snapshot)
    monkeypatch.setattr(
        library,
        "inspect_books",
        lambda *_: {"雾港来信": [{"index": 1, "label": "海雾", "doc_id": "private-doc", "chapters": 2}]},
    )
    monkeypatch.setattr(app_services, "ask_story_question", answer)
    runtime = Runtime()
    with TestClient(create_app(46711, runtime=runtime), base_url=HOST, headers={"Origin": HOST}) as client:
        code = runtime.invite()
        client.headers["Authorization"] = authenticate(client, code)
        assert client.post("/api/launch", json={"code": code}).status_code == 401
        assert client.put("/api/scope", json=SCOPE).status_code == 200
        yield client, runtime


def body(client):
    return {
        "request_id": str(uuid4()),
        "version": client.get("/api/library").json()["version"],
        "question": "谁点了灯？",
        "scope": SCOPE,
    }


def wait_for(client, job):
    until = monotonic() + 4
    while monotonic() < until:
        result = client.get("/api/jobs/" + job["id"]).json()
        if result["status"] in {"succeeded", "cancelled", "failed"}:
            return result
        sleep(0.01)
    pytest.fail("job did not finish")


def test_loopback_origin_session_and_projections(reader, monkeypatch):
    client, _ = reader
    assert client.get("/api/library", headers={"Authorization": ""}).status_code == 401
    assert client.get("/api/library", headers={"Host": "unrelated.invalid"}).status_code == 403
    assert client.put("/api/scope", json=SCOPE, headers={"Origin": "https://invalid.test"}).status_code == 403
    assert client.get("/api/library", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    response = client.get("/api/library")
    assert "private" not in response.text
    assert response.json()["indexed"] == 1 and response.json()["discovered"] == 8
    assert response.headers["cache-control"] == "no-store"
    assert "access-control-allow-origin" not in response.headers
    assert client.put("/api/scope", json={"book": "未知书"}).status_code == 404
    assert client.put("/api/scope", json={**SCOPE, "volumes": [2]}).status_code == 422
    assert (
        client.put("/api/scope", json={**SCOPE, "through": {"volume_index": 1, "chapter_index": 2}}).status_code == 422
    )
    settings = app_services.load_runtime_settings()
    settings.update(
        DEEPSEEK_API_KEY="NOT_PUBLIC", SILICONFLOW_API_KEY="NOT_PUBLIC", RAG_EXTRA_HEADERS_JSON="NOT_PUBLIC"
    )
    monkeypatch.setattr(app_services, "load_runtime_settings", lambda: settings)
    monkeypatch.setattr(
        app_services, "deepseek_api_base", lambda: "https://me:NOT_PUBLIC@host.example/v1?key=NOT_PUBLIC"
    )
    response = client.get("/api/settings")
    assert response.json()["chat_ready"] and "host.example" in response.text
    assert "NOT_PUBLIC" not in response.text and "HEADERS" not in response.text
    assert client.put("/api/settings", json={"key": "NOT_PUBLIC"}).status_code == 422
    assert "NOT_PUBLIC" not in client.put("/api/settings", json={"key": "NOT_PUBLIC"}).text
    assert client.post("/api/questions", json={**body(client), "path": "forbidden"}).status_code == 422


def test_idempotency_pins_page_reload_and_old_scope_expiration(reader, monkeypatch):
    client, runtime = reader
    calls = []

    def ask(**kwargs):
        calls.append(kwargs)
        return answer(**kwargs)

    monkeypatch.setattr(app_services, "ask_story_question", ask)
    request = body(client)
    job = client.post("/api/questions", json=request).json()
    assert wait_for(client, job)["status"] == "succeeded"
    assert client.post("/api/questions", json=request).json()["id"] == job["id"]
    assert len(calls) == 1
    assert client.post("/api/questions", json={**request, "question": "换问题"}).status_code == 409
    session = client.get("/api/session")
    assert "private" not in session.text
    (turn,) = session.json()["turns"]
    assert turn["answer"] == FRASE
    url = f"/api/answers/{turn['id']}/evidence/E1"
    assert client.get(url).json()["quotes"][0]["end"] == len(FRASE)
    other = {"Authorization": authenticate(client, runtime.invite())}
    assert client.get(url, headers=other).status_code == 404
    assert client.get("/api/jobs/" + job["id"], headers=other).status_code == 404
    pin = {"answer_id": turn["id"], "evidence_id": "E1"}
    assert client.post("/api/questions", json={**body(client), "pins": [{**pin, "text": FRASE}]}).status_code == 422
    second = client.post("/api/questions", json={**body(client), "pins": [pin]}).json()
    assert wait_for(client, second)["status"] == "succeeded"
    assert calls[1]["selected_contexts"][0]["page_content"] == FRASE
    assert len(calls[1]["question_history"]) == 2
    limited = {**SCOPE, "through": {"volume_index": 1, "chapter_index": 0}}
    assert client.put("/api/scope", json=limited).status_code == 200
    assert client.get(url).status_code == 404
    assert client.get("/api/session").json()["turns"] == []
    assert client.post("/api/questions", json={**body(client), "scope": limited, "pins": [pin]}).status_code == 404


def test_cancellation_late_answer_and_redacted_failure(reader, monkeypatch):
    client, _ = reader
    entered, release = Event(), Event()

    def delayed(**kwargs):
        entered.set()
        assert release.wait(5)
        return answer(**kwargs)

    monkeypatch.setattr(app_services, "ask_story_question", delayed)
    first = client.post("/api/questions", json=body(client)).json()
    try:
        assert entered.wait(2)
        assert client.get("/api/session").json()["current"]["id"] == first["id"]
        assert client.post("/api/questions", json=body(client)).status_code == 409
        response = client.post(f"/api/jobs/{first['id']}/cancel")
        assert response.json()["status"] == "cancelled"
        assert client.get("/api/session").json()["turns"] == []
        second = client.post("/api/questions", json=body(client)).json()
    finally:
        release.set()
    assert wait_for(client, second)["status"] == "succeeded"
    assert wait_for(client, first)["status"] == "cancelled"
    assert [t["id"] for t in client.get("/api/session").json()["turns"]] == [second["id"]]

    def fail(**kwargs):
        raise TimeoutError("NOT_PUBLIC")

    monkeypatch.setattr(app_services, "ask_story_question", fail)
    third = client.post("/api/questions", json=body(client)).json()
    failed = wait_for(client, third)
    assert failed["status"] == "failed" and "NOT_PUBLIC" not in json.dumps(failed)
    assert len(client.get("/api/session").json()["turns"]) == 1


def test_preview_is_bound_to_the_upload_and_session(reader, monkeypatch):
    client, runtime = reader
    monkeypatch.setattr(
        app_services,
        "preview_incremental_update",
        lambda paths, **kw: {"updated_files": 1, "files": {"updated": [paths[0].name]}},
    )
    url = "/api/imports/preview"
    assert client.post(url, files={"files": ("../outside.txt", b"x")}, data={"book": "书"}).status_code == 422
    response = client.post(url, files={"files": ("A.txt", b"source")}, data={"book": "书"})
    assert response.status_code == 200, response.text
    preview = response.json()
    assert "source" not in response.text and "storyrag-web-" not in response.text
    data = {"request_id": str(uuid4()), "version": preview["version"], "preview_id": preview["id"]}
    assert client.post("/api/imports", json=data).status_code == 409
    data["overwrite"] = True
    other = {"Authorization": authenticate(client, runtime.invite())}
    assert client.post("/api/imports", json=data, headers=other).status_code == 409
    written = []
    monkeypatch.setattr(
        app_services, "update_corpus_incrementally", lambda paths, **kw: written.append(paths[0].read_bytes())
    )
    job = client.post("/api/imports", json=data).json()
    assert wait_for(client, job)["status"] == "succeeded"
    assert written == [b"source"]


@pytest.mark.parametrize("fail", [False, True])
def test_import_publishes_catalog_and_status_together(reader, monkeypatch, fail):
    client, runtime = reader
    started, release = Event(), Event()
    original = client.get("/api/library").json()
    monkeypatch.setattr(app_services, "preview_incremental_update", lambda *a, **kw: {"files": {"added": ["B.txt"]}})

    def write(*args, **kwargs):
        started.set()
        assert release.wait(5)
        if fail:
            raise RuntimeError("PRIVATE_ERROR")
        monkeypatch.setattr(library, "revision", lambda: "new-version")
        monkeypatch.setattr(app_services, "load_workspace_snapshot", lambda: {**snapshot(), "source_file_count": 9})

    monkeypatch.setattr(app_services, "update_corpus_incrementally", write)
    preview = client.post("/api/imports/preview", files={"files": ("B.txt", b"text")}, data={"book": "书"}).json()
    data = {"request_id": str(uuid4()), "version": preview["version"], "preview_id": preview["id"]}
    job = client.post("/api/imports", json=data).json()
    try:
        assert started.wait(3)
        assert client.get("/api/library").json() == original
        assert client.get("/api/session").json()["current"]["status"] == "running"
        assert client.post("/api/questions", json=body(client)).status_code == 409
    finally:
        release.set()
    final = wait_for(client, job)
    assert final["status"] == ("failed" if fail else "succeeded")
    assert "PRIVATE_ERROR" not in str(final)
    assert runtime.pending == 0 and not runtime.writing
    current = client.get("/api/library").json()
    assert current["version"] == (original["version"] if fail else "new-version")
    assert current["discovered"] == (8 if fail else 9)
