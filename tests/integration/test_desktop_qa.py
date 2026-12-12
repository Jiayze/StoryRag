from __future__ import annotations

from threading import Event
from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QApplication

from core import OperationCancelled
from desktop_app import window as window_module
from llm.schemas import ServiceResponse

QUESTION = "  角色为何离开？\n请解释。  \n"
NEXT_QUESTION = "  他去了哪里？\n"
HISTORY = [
    {"role": "user", "content": "上一问"},
    {"role": "assistant", "content": "上一答"},
]


def answer_payload(answer="为了寻找同伴。"):
    return {
        "retrieval_result": SimpleNamespace(
            retrieval_query="离开原因",
            keywords=[],
            query_plan=SimpleNamespace(core_question=QUESTION.strip(), retrieval_focus="离开原因", query_modes=()),
            chunks=[],
        ),
        "validated_response": ServiceResponse(is_related=True, answer=answer, reason="离线模拟"),
    }


@pytest.fixture(scope="module")
def qt_app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def qa_window(qt_app, monkeypatch):
    monkeypatch.setattr(window_module.StoryRagWindow, "refresh_workspace", lambda self: None)
    window = window_module.StoryRagWindow(auto_refresh_models=False)
    monkeypatch.setattr(window, "_selected_search_scope", lambda: {"corpora": ["模拟知识库"], "volumes": {}})
    monkeypatch.setattr(window_module, "ask_story_question", lambda **kwargs: answer_payload())
    window.has_corpora = True
    window.chat_history = [message.copy() for message in HISTORY]
    for message in HISTORY:
        window._append_chat(message["role"], message["content"])
    window.show()
    qt_app.processEvents()
    yield window
    assert window.question_pool.waitForDone(5000)
    assert window.thread_pool.waitForDone(5000)
    qt_app.processEvents()
    window.close()
    qt_app.processEvents()


def send_question(window, question=QUESTION):
    window.question_input.setPlainText(question)
    window.send_button.click()
    assert window.foreground_worker is not None
    return window.foreground_worker


def assert_restored(window, question=QUESTION):
    assert window.question_input.toPlainText() == question
    assert window.chat_history == HISTORY
    assert not window.query_records
    assert window.query_record_list.count() == 0
    assert window.chat_layout.count() == 3
    assert not window.question_input.isReadOnly()
    assert window.send_button.isEnabled()
    assert window.stop_question_button.isHidden()


def test_success_commits_one_pair_and_keeps_request_history_private(qa_window, qt_app, monkeypatch):
    window = qa_window
    requests = []

    def answer(**kwargs):
        requests.append(kwargs)
        return answer_payload()

    monkeypatch.setattr(window_module, "ask_story_question", answer)
    worker = send_question(window)
    window.clear_chat()
    assert window.chat_history == HISTORY
    assert window.chat_layout.count() == 4
    assert window.question_input.isReadOnly()
    assert window.stop_question_button.isVisible()
    assert not window.clear_chat_button.isEnabled()
    assert not window.send_button.isEnabled()

    assert window.question_pool.waitForDone(5000)
    qt_app.processEvents()
    worker.signals.result.emit(answer_payload("重复回答"))
    qt_app.processEvents()

    user_message = {"role": "user", "content": QUESTION.strip()}
    assert requests[0]["question_history"] == [*HISTORY, user_message]
    assert requests[0]["question_history"][0] is not window.chat_history[0]
    assert requests[0]["cancel_event"] is worker.cancel_event
    assert window.chat_history == [*HISTORY, user_message, {"role": "assistant", "content": "为了寻找同伴。"}]
    assert window.chat_layout.count() == 5
    assert window.query_record_list.count() == 1
    assert window.query_record_list.currentRow() == 0
    assert "\n" not in window.query_record_list.item(0).text()
    assert window.send_button.isEnabled()
    assert window.clear_chat_button.isEnabled()

    monkeypatch.setattr(window, "_selected_search_scope", lambda: {"corpora": ["之后选择的知识库"], "volumes": {}})
    window.restore_query_record(0)
    assert "模拟知识库" in window.details_browser.toPlainText()


@pytest.mark.parametrize("outcome", ["error", "cancelled", "render_error", "record_error"])
def test_unsuccessful_request_restores_input_without_history(qa_window, qt_app, monkeypatch, block_modal_dialogs, outcome):
    window = qa_window

    def answer(**kwargs):
        if outcome == "error":
            raise RuntimeError("模拟服务失败")
        if outcome == "cancelled":
            raise OperationCancelled("模拟协作取消")
        payload = answer_payload()
        if outcome == "render_error":
            del payload["retrieval_result"].query_plan
        return payload

    def fail_to_store_record(record):
        raise RuntimeError("模拟记录写入失败")

    with monkeypatch.context() as request_patch:
        request_patch.setattr(window_module, "ask_story_question", answer)
        if outcome == "record_error":
            request_patch.setattr(window, "_store_query_record", fail_to_store_record)
        send_question(window)
        assert window.question_pool.waitForDone(5000)
        qt_app.processEvents()

    assert_restored(window)
    assert not window.active_workers
    assert window.import_button.isEnabled()
    assert [name for name, _ in block_modal_dialogs] == ([] if outcome == "cancelled" else ["critical"])

    window.send_button.click()
    assert window.question_pool.waitForDone(5000)
    qt_app.processEvents()
    assert len(window.chat_history) == 4
    assert len(window.query_records) == 1


@pytest.mark.parametrize("late_outcome", ["success", "error", "cancelled"])
def test_resend_before_cancelled_worker_finishes(qa_window, qt_app, monkeypatch, block_modal_dialogs, late_outcome):
    window = qa_window
    old_started, release_old = Event(), Event()
    new_started, release_new = Event(), Event()
    new_requests = []

    def answer(*, question, **kwargs):
        if question == QUESTION.strip():
            old_started.set()
            assert release_old.wait(5)
            if late_outcome == "error":
                raise RuntimeError("迟到的错误")
            if late_outcome == "cancelled":
                raise OperationCancelled("迟到的取消")
            return answer_payload("迟到的回答")
        new_requests.append(kwargs)
        new_started.set()
        assert release_new.wait(5)
        return answer_payload("去了下一站。")

    monkeypatch.setattr(window_module, "ask_story_question", answer)
    try:
        old_worker = send_question(window)
        assert old_started.wait(5)
        window.stop_question_button.click()
        assert old_worker.cancel_event.is_set()
        assert old_worker in window.active_workers
        assert_restored(window)
        assert not window.import_button.isEnabled()

        new_worker = send_question(window, NEXT_QUESTION)
        assert new_worker is not old_worker
        assert not new_started.is_set()
        assert old_worker in window.active_workers
        busy_text = window.status_label.text()
        release_old.set()
        assert new_started.wait(5)
        qt_app.processEvents()

        assert window.foreground_worker is new_worker
        assert window.pending_question == NEXT_QUESTION
        assert window.question_input.toPlainText() == ""
        assert window.status_label.text() == busy_text
        assert not window.send_button.isEnabled()
        assert window.stop_question_button.isVisible()
        assert window.chat_history == HISTORY
        assert not window.query_records
        assert window.active_workers == [new_worker]

        release_new.set()
        assert window.question_pool.waitForDone(5000)
        qt_app.processEvents()
        new_message = {"role": "user", "content": NEXT_QUESTION.strip()}
        assert new_requests[0]["question_history"] == [*HISTORY, new_message]
        assert window.chat_history == [*HISTORY, new_message, {"role": "assistant", "content": "去了下一站。"}]
        assert len(window.query_records) == 1
        assert window.send_button.isEnabled()
        assert window.import_button.isEnabled()
        assert not block_modal_dialogs
    finally:
        release_old.set()
        release_new.set()


def test_stop_queued_question_keeps_new_draft_when_old_result_is_delivered(qa_window, qt_app, monkeypatch):
    window = qa_window
    old_started, release_old = Event(), Event()
    calls = []

    def answer(*, question, **kwargs):
        calls.append(question)
        old_started.set()
        assert release_old.wait(5)
        return answer_payload()

    monkeypatch.setattr(window_module, "ask_story_question", answer)
    try:
        old_worker = send_question(window)
        assert old_started.wait(5)
        window.stop_question_button.click()
        queued_worker = send_question(window, NEXT_QUESTION)
        window.stop_question_button.click()

        assert queued_worker.cancel_event.is_set()
        assert window.active_workers == [old_worker]
        assert_restored(window, NEXT_QUESTION)
        window.question_input.setPlainText("正在编辑的新草稿")
        release_old.set()
        assert window.question_pool.waitForDone(5000)
        qt_app.processEvents()

        assert calls == [QUESTION.strip()]
        assert_restored(window, "正在编辑的新草稿")
        assert not window.active_workers
        assert window.import_button.isEnabled()
    finally:
        release_old.set()


def test_close_cancels_question_and_waits_for_the_last_worker(qa_window, qt_app, monkeypatch):
    window = qa_window
    release_answer, release_model_refresh = Event(), Event()

    def answer(**kwargs):
        assert release_answer.wait(5)
        return answer_payload()

    def model_options(*args, **kwargs):
        assert release_model_refresh.wait(5)
        return {}

    monkeypatch.setattr(window_module, "ask_story_question", answer)
    monkeypatch.setattr(window_module, "load_chat_model_options", model_options)
    monkeypatch.setattr(window_module.QMessageBox, "question", lambda *args: window_module.QMessageBox.Yes)
    try:
        worker = send_question(window)
        window.refresh_model_options(show_message=False)
        window.close()
        assert window.isVisible()
        assert worker.cancel_event.is_set()
        assert window.question_input.toPlainText() == QUESTION

        release_answer.set()
        assert window.question_pool.waitForDone(5000)
        qt_app.processEvents()
        assert window.isVisible()
        assert window.active_workers == [window.model_refresh_worker]

        release_model_refresh.set()
        assert window.thread_pool.waitForDone(5000)
        qt_app.processEvents()
        qt_app.processEvents()
        assert not window.isVisible()
        assert window.chat_history == HISTORY
        assert not window.query_records
    finally:
        release_answer.set()
        release_model_refresh.set()


def test_workspace_worker_still_completes(qa_window, qt_app):
    window = qa_window
    results = []
    window._run_async(
        lambda: "完成",
        busy_text="模拟任务",
        success_handler=results.append,
        error_title="模拟失败",
    )
    assert not window.send_button.isEnabled()
    assert window.stop_question_button.isHidden()
    assert window.thread_pool.waitForDone(5000)
    qt_app.processEvents()
    assert results == ["完成"]
    assert window.send_button.isEnabled()
    assert window.rebuild_button.isEnabled()
    assert window.chat_history == HISTORY


@pytest.mark.parametrize("outcome", ["timeout", "json", "empty", "insufficient"])
@pytest.mark.parametrize("multi", [False, True])
def test_model_failure_reaches_real_window_without_committing(qa_window, qt_app, monkeypatch, block_modal_dialogs, outcome, multi):
    from qa import decomposition, service
    from retrieval.models import QuerySubQuestion, RetrievalResult

    plan = SimpleNamespace(core_question="问题", query_modes=("fact",), retrieval_focus="问题", premise_claims=[],
                           should_decompose=multi, sub_questions=[QuerySubQuestion("甲", "甲？"), QuerySubQuestion("乙", "乙？")])
    monkeypatch.setattr(decomposition, "analyze_query", lambda *a, **kw: plan)
    monkeypatch.setattr(decomposition, "relevant_alias_entries", lambda *a: [])
    monkeypatch.setattr(decomposition, "retrieve_context", lambda *a, **kw: RetrievalResult("问", "问", [], plan, []))
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        if outcome == "timeout":
            raise TimeoutError("PRIVATE_PROVIDER_ERROR_BODY")
        body = {
            "json": "PRIVATE_PROVIDER_INVALID_JSON",
            "empty": '{"answer": "", "reason":"", "is_related":true}',
            "insufficient": '{"answer":"没有足够证据。","reason":"未检索到原文","answer_mode":"insufficient","is_related":false}',
        }[outcome]
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=body))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(window_module, "ask_story_question", lambda **kw: service.ask_story_question(client=client, vector_db=object(), **kw))
    send_question(qa_window)
    assert qa_window.question_pool.waitForDone(5000)
    qt_app.processEvents()
    if outcome == "insufficient":
        assert len(calls) == 1
        assert len(qa_window.query_records) == 1
        assert "没有足够证据" in qa_window.chat_history[-1]["content"]
        assert not block_modal_dialogs
    else:
        assert len(calls) == 2
        assert_restored(qa_window)
        assert [name for name, _ in block_modal_dialogs] == ["critical"]
        assert "PRIVATE_PROVIDER" not in str(block_modal_dialogs)
