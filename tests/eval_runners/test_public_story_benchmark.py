"""公开故事基准的离线测试：只使用人工文本和临时文件。"""

from __future__ import annotations

import json
import zipfile

import pytest

from eval.runners import prepare_public_story_benchmark as benchmark


@pytest.fixture
def make_record():
    """构造最小官方记录，避免测试读取正式语料或向量库。"""
    def make(record_id="q-001", **changes):
        row = {
            "id": record_id,
            "context": "旅人守住了桥。",
            "query": "旅人守住了什么？",
            "answer": "桥",
            "refered_chunk": "旅人守住了桥。",
        }
        row.update(changes)
        return row

    return make


@pytest.mark.parametrize("second_bucket", ["small", "large"])
def test_duplicate_official_ids_are_rejected_across_length_buckets(make_record, second_bucket):
    rows = {"small": [make_record()]}
    rows.setdefault(second_bucket, []).append(make_record(context="船夫驶过了桥。"))

    with pytest.raises(ValueError, match="ID.*重复"):
        benchmark.prepare_clongeval_records(rows)


@pytest.mark.parametrize("record_id", ["", " \n\t", None, 17])
def test_blank_or_non_string_official_ids_are_rejected(make_record, record_id):
    with pytest.raises(ValueError, match="ID.*为空"):
        benchmark.prepare_clongeval_records({"small": [make_record(record_id)]})


@pytest.mark.parametrize("field", ["context", "query", "answer", "refered_chunk"])
@pytest.mark.parametrize("value", ["", " \n\t", None, 17])
def test_empty_or_non_string_required_fields_are_rejected(make_record, field, value):
    with pytest.raises(ValueError, match="字段缺失或为空"):
        benchmark.prepare_clongeval_records({"small": [make_record(**{field: value})]})


def test_original_question_and_answer_are_preserved_without_normalizing(make_record):
    query = "  谁拿到了Ａ钥匙？\r\n请说明。  "
    answer = "  旅人\r\n（Ａ钥匙）  "
    row = make_record("official-007", query=query, answer=answer,
                      chatglm_length=101, qwen_length=102, internlm2_length=103)

    _, questions = benchmark.prepare_clongeval_records({"small": [row]})
    question = questions[0]

    assert question["id"] == "clongeval-official-007"
    assert question["source_record_id"] == "official-007"
    assert question["question"] == query
    assert question["gold_answer"] == answer
    assert question["gold_answers"] == [answer]
    assert question["source_lengths"] == {
        "chatglm_length": 101, "qwen_length": 102, "internlm2_length": 103,
    }
    assert question["gold_chunk_id"] is None
    assert question["gold_chunk_ids"] is None


def test_gold_coordinates_match_saved_normalized_body_and_are_idempotent(make_record, tmp_path):
    row = make_record(context="全文\n  序章　ＡＢ\r\n  第二行\t证据　\r\n尾声  ",
                      refered_chunk="ＡＢ\r\n 第二行　证据  ")
    documents, questions = benchmark.prepare_clongeval_records({"small": [row]})
    document = next(iter(documents.values()))
    question = questions[0]

    assert document["text"] == "序章 AB\n第二行 证据\n尾声"
    assert question["gold_evidence"] == "AB\n第二行 证据"
    assert question["gold_evidence_spans"] == [{"char_start": 3, "char_end": 12}]
    assert question["evidence_location_status"] == "unique"
    assert (question["gold_char_start"], question["gold_char_end"]) == (3, 12)

    # 写入独立临时正文后，坐标仍必须切出同一证据；不能依赖原始全文的偏移。
    path = tmp_path / question["doc_name"]
    path.write_text(document["text"], encoding="utf-8")
    persisted = path.read_text(encoding="utf-8")
    assert persisted[3:12] == question["gold_evidence"]
    assert benchmark.normalize_text(persisted) == persisted

    normalized_row = dict(row, context=persisted, refered_chunk=question["gold_evidence"])
    documents_again, questions_again = benchmark.prepare_clongeval_records({"small": [normalized_row]})
    assert documents_again == documents
    assert questions_again == questions


def test_fulltext_prefix_is_removed_from_both_body_and_evidence(make_record):
    raw_body = "全文\n  旅人拿起了Ａ钥匙。\r\n  尾声  "
    documents, questions = benchmark.prepare_clongeval_records({
        "small": [make_record(context=raw_body, refered_chunk=raw_body)],
    })
    document = next(iter(documents.values()))
    question = questions[0]
    expected_body = "旅人拿起了A钥匙。\n尾声"

    assert document["text"] == expected_body
    assert question["gold_evidence"] == expected_body
    assert question["gold_char_start"] == 0
    assert question["gold_char_end"] == len(expected_body)
    assert question["gold_evidence_spans"] == [
        {"char_start": 0, "char_end": len(expected_body)},
    ]


@pytest.mark.parametrize("text,evidence,expected", [
    ("aaaa", "aa", [(0, 2), (1, 3), (2, 4)]),
    ("门开了。门开了。", "门开了。", [(0, 4), (4, 8)]),
    ("桥", "桥", [(0, 1)]),
    ("旅人走过桥", "旅人", [(0, 2)]),
    ("旅人走过桥", "桥", [(4, 5)]),
    ("旅人走过桥", "船", []),
    ("旅人走过桥", "", []),
])
def test_all_occurrences_preserves_overlaps_and_exact_boundaries(text, evidence, expected):
    spans = benchmark.all_occurrences(text, evidence)

    assert [(span["char_start"], span["char_end"]) for span in spans] == expected
    assert all(text[span["char_start"]:span["char_end"]] == evidence for span in spans)


def test_repeated_evidence_keeps_all_alternatives_without_selecting_first(make_record):
    documents, questions = benchmark.prepare_clongeval_records({
        "medium": [make_record(context="门开了。钟声响了。门开了。", refered_chunk="门开了。")],
    })
    question = questions[0]
    text = documents[question["story_id"]]["text"]

    assert question["evidence_location_status"] == "multiple"
    assert question["gold_evidence_spans"] == [
        {"char_start": 0, "char_end": 4}, {"char_start": 9, "char_end": 13},
    ]
    assert question["gold_char_start"] is None
    assert question["gold_char_end"] is None
    for span in question["gold_evidence_spans"]:
        assert text[span["char_start"]:span["char_end"]] == "门开了。"


def test_missing_evidence_is_explicit_and_question_is_not_dropped(make_record):
    documents, questions = benchmark.prepare_clongeval_records({
        "large": [make_record(refered_chunk="船夫看见了灯塔。")],
    })

    assert len(questions) == 1
    question = questions[0]
    assert question["gold_evidence"] == "船夫看见了灯塔。"
    assert question["evidence_location_status"] == "missing"
    assert question["gold_evidence_spans"] == []
    assert question["gold_char_start"] is None
    assert question["gold_char_end"] is None
    summary = benchmark.summarize(documents, questions)
    assert summary["questions_with_located_evidence"] == 0
    assert summary["evidence_location_status"] == {"missing": 1}


def test_same_context_across_length_buckets_is_deduplicated_without_assigning_splits(make_record):
    documents, questions = benchmark.prepare_clongeval_records({
        "small": [make_record("small-q", query="谁守桥？")],
        "medium": [make_record("medium-q", context="  旅人守住了桥。\r\n", query="守住了什么？")],
        "large": [make_record("large-q", query="旅人做了什么？")],
    })

    assert len(documents) == 1
    story_id, document = next(iter(documents.items()))
    assert document["length_buckets"] == ["small", "medium", "large"]
    assert {question["story_id"] for question in questions} == {story_id}
    assert {question["split"] for question in questions} == {"unassigned"}
    assert {question["length_bucket"] for question in questions} == {"small", "medium", "large"}
    summary = benchmark.summarize(documents, questions)
    assert summary["questions"] == 3
    assert summary["unique_contexts"] == 1
    assert summary["cross_bucket_exact_contexts"] == [story_id]
    assert all(bucket["questions"] == bucket["unique_contexts"] == 1
               for bucket in summary["by_bucket"].values())


def test_story_identity_is_stable_when_row_order_or_subset_changes(make_record):
    first = make_record("first", context="旅人找到了钥匙。", refered_chunk="钥匙")
    second = make_record("second", context="船夫点亮了灯。", refered_chunk="灯")
    third = make_record("third", context="  旅人找到了钥匙。  ", refered_chunk="钥匙")

    documents, questions = benchmark.prepare_clongeval_records({"small": [first, second, third]})
    reordered_documents, reordered_questions = benchmark.prepare_clongeval_records({
        "small": [third, second, first],
    })
    subset_documents, subset_questions = benchmark.prepare_clongeval_records({"large": [second]})

    assert documents == reordered_documents
    assert {q["id"]: q["story_id"] for q in questions} == {
        q["id"]: q["story_id"] for q in reordered_questions
    }
    assert questions[0]["story_id"] == questions[2]["story_id"]
    assert questions[0]["story_id"] != questions[1]["story_id"]
    assert subset_questions[0]["story_id"] == questions[1]["story_id"]
    assert set(subset_documents) == {questions[1]["story_id"]}


def test_duplicate_question_groups_use_normalized_question_and_context_identity(make_record):
    documents, questions = benchmark.prepare_clongeval_records({
        "small": [
            make_record("same-1", context="旅人找到了钥匙。", query="　钥匙在哪？　", refered_chunk="钥匙"),
            make_record("different-query", context="旅人找到了钥匙。", query="谁拿着钥匙？", refered_chunk="钥匙"),
        ],
        "medium": [make_record("same-2", context=" 旅人找到了钥匙。 ", query="钥匙在哪?", refered_chunk="钥匙")],
        "large": [make_record("different-story", context="旅人把钥匙交给了守卫。", query="钥匙在哪?", refered_chunk="钥匙")],
    })

    summary = benchmark.summarize(documents, questions)

    assert summary["duplicate_question_groups"] == [["clongeval-same-1", "clongeval-same-2"]]
    assert summary["unique_contexts"] == 2


def test_summary_counts_located_alternatives_and_unique_contexts_per_bucket(make_record):
    documents, questions = benchmark.prepare_clongeval_records({
        "small": [
            make_record("unique", context="甲带着钥匙。", query="甲带什么？", refered_chunk="钥匙"),
            make_record("missing", context="甲带着钥匙。", query="甲见过谁？", refered_chunk="乙丙"),
        ],
        "medium": [make_record("multiple", context="灯亮了。灯亮了。", query="灯怎样？", refered_chunk="灯亮了。")],
        "large": [make_record("shared", context="甲带着钥匙。", query="谁带钥匙？", refered_chunk="钥匙")],
    })

    summary = benchmark.summarize(documents, questions)

    assert summary["questions"] == 4
    assert summary["unique_contexts"] == 2
    assert summary["unique_context_chars"] == 14
    assert summary["questions_with_located_evidence"] == 3
    assert summary["evidence_location_status"] == {"unique": 2, "missing": 1, "multiple": 1}
    assert summary["by_bucket"]["small"] == {
        "questions": 2, "unique_contexts": 1,
        "context_chars_min": 6, "context_chars_max": 6, "context_chars_median": 6,
        "evidence_chars_median": 2, "evidence_chars_max": 2,
    }
    assert summary["by_bucket"]["medium"] == {
        "questions": 1, "unique_contexts": 1,
        "context_chars_min": 8, "context_chars_max": 8, "context_chars_median": 8,
        "evidence_chars_median": 4, "evidence_chars_max": 4,
    }
    assert len(summary["cross_bucket_exact_contexts"]) == 1


def test_empty_summary_has_no_fabricated_buckets_or_statistics():
    assert benchmark.summarize({}, []) == {
        "questions": 0,
        "unique_contexts": 0,
        "evidence_location_status": {},
        "questions_with_located_evidence": 0,
        "unique_context_chars": 0,
        "duplicate_question_groups": [],
        "cross_bucket_exact_contexts": [],
        "by_bucket": {},
    }


@pytest.fixture
def fairytale_sections():
    """段号故意不按数值排序，用于验证正文遵循官方 CSV 的行顺序。"""
    return [
        {"section": "20", "text": "  Ａ traveler\r\n walked\t north.  "},
        {"section": "3", "text": "  The moon　rose.  "},
        {"section": "11", "text": "The gate opened."},
    ]


@pytest.fixture
def make_fairytale_question():
    """非标准评分答案使用明显不同的文本，防止被误混入参考答案。"""
    def make(**changes):
        row = {
            "question_id": "official-01",
            "question": "Who walked north?",
            "answer1": "The traveler",
            "answer2": "非标准评分答案二",
            "answer3": "非标准评分答案三",
            "answer4": "A traveler",
            "answer5": "非标准评分答案五",
            "answer6": "非标准评分答案六",
            "cor_section": "20",
            "local-or-sum": "local",
            "attribute1": "character",
            "attribute2": "action",
            "ex-or-im1": "explicit",
            "ex-or-im2": "implicit",
        }
        row.update(changes)
        return row

    return make


def test_fairytale_body_uses_csv_order_and_section_spans_slice_normalized_text(
    fairytale_sections, make_fairytale_question, tmp_path,
):
    documents, questions = benchmark.prepare_fairytale_records([
        ("val", "synthetic-tale", fairytale_sections,
         [make_fairytale_question(cor_section="20,3,11")]),
    ])
    document = next(iter(documents.values()))
    question = questions[0]
    expected_sections = ["A traveler\nwalked north.", "The moon rose.", "The gate opened."]

    assert document["text"] == "\n\n".join(expected_sections)
    assert benchmark.normalize_text(document["text"]) == document["text"]
    assert [span["section_id"] for span in question["gold_evidence_spans"]] == ["20", "3", "11"]
    path = tmp_path / question["doc_name"]
    path.write_text(document["text"], encoding="utf-8")
    persisted = path.read_text(encoding="utf-8")

    for span, expected in zip(question["gold_evidence_spans"], expected_sections, strict=False):
        assert persisted[span["char_start"]:span["char_end"]] == expected
    assert question["gold_evidence_spans"][0]["char_start"] == 0
    assert question["gold_evidence_spans"][-1]["char_end"] == len(persisted)
    for left, right in zip(question["gold_evidence_spans"], question["gold_evidence_spans"][1:], strict=False):
        assert persisted[left["char_end"]:right["char_start"]] == "\n\n"
    assert question["evidence_location_status"] == "mapped_sections"
    assert question["gold_char_start"] is None
    assert question["gold_char_end"] is None


def test_fairytale_repeated_related_sections_form_one_joint_reference_group(
    fairytale_sections, make_fairytale_question,
):
    documents, questions = benchmark.prepare_fairytale_records([
        ("test", "synthetic-tale", fairytale_sections,
         [make_fairytale_question(cor_section="3, 20,3, 11,20")]),
    ])
    question = questions[0]
    spans = question["gold_evidence_spans"]

    assert [span["section_id"] for span in spans] == ["3", "20", "11"]
    assert len(spans) == 3
    # 相关段落必须一起构成一个 gold 组，不能误当成任取一段即可的替代证据。
    assert question["gold_evidence_sets"] == [spans]
    assert len(question["gold_evidence_sets"]) == 1
    assert len(question["gold_evidence_sets"][0]) == 3
    text = documents[question["story_id"]]["text"]
    assert [text[span["char_start"]:span["char_end"]] for span in spans] == [
        "The moon rose.", "A traveler\nwalked north.", "The gate opened.",
    ]


@pytest.mark.parametrize("cor_section", ["", " \t", ", ,", "99", "20,99"])
def test_fairytale_unknown_or_empty_related_sections_are_rejected(
    fairytale_sections, make_fairytale_question, cor_section,
):
    with pytest.raises(ValueError, match="相关证据段落编号缺失"):
        benchmark.prepare_fairytale_records([
            ("train", "synthetic-tale", fairytale_sections,
             [make_fairytale_question(cor_section=cor_section)]),
        ])


@pytest.mark.parametrize("duplicate_section", ["20", " 20 "])
def test_fairytale_duplicate_section_ids_keep_body_and_only_affected_questions_are_ambiguous(
    fairytale_sections, make_fairytale_question, duplicate_section,
):
    fairytale_sections.append({"section": duplicate_section, "text": "A different ending."})
    documents, questions = benchmark.prepare_fairytale_records([
        ("train", "synthetic-tale", fairytale_sections, [
            make_fairytale_question(cor_section="20,11"),
            make_fairytale_question(question_id="unique-section", cor_section="3,11"),
        ]),
    ])
    text = next(iter(documents.values()))["text"]

    assert text == (
        "A traveler\nwalked north.\n\nThe moon rose.\n\n"
        "The gate opened.\n\nA different ending."
    )
    affected, unaffected = questions
    assert affected["evidence_location_status"] == "ambiguous_section_id"
    assert affected["ambiguous_section_ids"] == ["20"]
    assert affected["gold_evidence_sets"] == []
    assert affected["gold_char_start"] is None
    assert affected["gold_char_end"] is None
    # 歧义题保留全部候选坐标供核对，同时不提供可以评分的参考证据组。
    assert {(span["section_id"], text[span["char_start"]:span["char_end"]])
            for span in affected["gold_evidence_spans"]} == {
        ("20", "A traveler\nwalked north."),
        ("20", "A different ending."),
        ("11", "The gate opened."),
    }
    assert unaffected["evidence_location_status"] == "mapped_sections"
    assert unaffected["ambiguous_section_ids"] == []
    assert unaffected["gold_evidence_sets"] == [unaffected["gold_evidence_spans"]]
    assert [span["section_id"] for span in unaffected["gold_evidence_spans"]] == ["3", "11"]


@pytest.mark.parametrize("section_id", ["", " \t"])
def test_fairytale_empty_body_section_ids_are_rejected(
    fairytale_sections, make_fairytale_question, section_id,
):
    fairytale_sections.append({"section": section_id, "text": "An ending without a section ID."})

    with pytest.raises(ValueError, match="段落编号为空"):
        benchmark.prepare_fairytale_records([
            ("train", "synthetic-tale", fairytale_sections, [make_fairytale_question()]),
        ])


def test_fairytale_repeated_official_question_ids_keep_distinct_row_ids(
    fairytale_sections, make_fairytale_question,
):
    first = make_fairytale_question(question_id="repeated-id", question="Who walked north?")
    second = make_fairytale_question(question_id="repeated-id", question="What opened?", cor_section="11")
    _, questions = benchmark.prepare_fairytale_records([
        ("train", "synthetic-tale", fairytale_sections, [first, second]),
    ])

    assert len(questions) == 2
    assert [question["id"] for question in questions] == [
        "fairytale-train-synthetic-tale-001", "fairytale-train-synthetic-tale-002",
    ]
    assert [question["source_record_id"] for question in questions] == ["repeated-id", "repeated-id"]
    assert [question["question"] for question in questions] == ["Who walked north?", "What opened?"]
    assert questions[0]["gold_evidence_spans"] != questions[1]["gold_evidence_spans"]


@pytest.mark.parametrize("split", ["train", "val", "test"])
@pytest.mark.parametrize("answer4", ["A traveler", "The traveler", " \t"])
def test_fairytale_standard_reference_answers_follow_split_and_are_deduplicated(
    fairytale_sections, make_fairytale_question, split, answer4,
):
    row = make_fairytale_question(answer4=answer4)
    _, questions = benchmark.prepare_fairytale_records([
        (split, "synthetic-tale", fairytale_sections, [row]),
    ])
    question = questions[0]
    expected = ["The traveler"]
    if split in ("val", "test") and answer4 == "A traveler":
        expected.append("A traveler")

    assert question["gold_answer"] == "The traveler"
    assert question["gold_answers"] == expected
    assert not set(question["gold_answers"]).intersection(row[key] for key in (
        "answer2", "answer3", "answer5", "answer6",
    ))


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_fairytale_official_split_and_narrative_attributes_are_preserved(
    fairytale_sections, make_fairytale_question, split,
):
    row = make_fairytale_question(question="  Who walked north?\r\nExplain.  ",
                                 answer1="  The traveler  ")
    documents, questions = benchmark.prepare_fairytale_records([
        (split, "synthetic-tale", fairytale_sections, [row]),
    ])
    question = questions[0]
    document = documents[question["story_id"]]

    assert question["split"] == split
    assert document["splits"] == [split]
    assert question["source_story"] == "synthetic-tale"
    assert document["source_stories"] == ["synthetic-tale"]
    assert question["language"] == "en"
    assert question["question"] == row["question"]
    assert question["gold_answer"] == row["answer1"]
    assert question["narrative_attributes"] == {
        "local-or-sum": "local", "attribute1": "character", "attribute2": "action",
        "ex-or-im1": "explicit", "ex-or-im2": "implicit",
    }


def test_fairytale_archive_preparation_excludes_all_copy_and_writes_only_temporary_files(
    tmp_path, monkeypatch,
):
    archive_path = tmp_path / "synthetic-fairytale.zip"
    prefix = "FairytaleQA-fixture/data-by-train-split"
    questions_csv = (
        "question_id,question,answer1,answer4,cor_section\n"
        "official-01,Who walked?,The traveler,A traveler,1\n"
    )
    sections_csv = "section,text\n1,The traveler walked.\n"
    with zipfile.ZipFile(archive_path, "w") as archive:
        for split in ("train", "val", "test", "all"):
            archive.writestr(f"{prefix}/questions/{split}/synthetic-questions.csv", questions_csv)
            archive.writestr(f"{prefix}/section-stories/{split}/synthetic-story.csv", sections_csv)

    out_dir = tmp_path / "experiments"
    out_dir.mkdir()
    (out_dir / "fairytale_source_manifest.json").write_text(json.dumps({
        "archive_path": archive_path.name,
        "archive_sha256": benchmark.sha256(archive_path),
        "repository_commit": "synthetic-fixed-commit",
    }), encoding="utf-8")
    prepared_dir = tmp_path / "prepared"
    monkeypatch.setattr(benchmark, "ROOT", tmp_path)
    monkeypatch.setattr(benchmark, "OUT", out_dir)
    monkeypatch.setattr(benchmark, "PREPARED", prepared_dir)

    benchmark.prepare_fairytale()

    payload = json.loads((prepared_dir / "fairytale/questions/FairytaleQA-full.json").read_text(encoding="utf-8"))
    summary = json.loads((out_dir / "fairytale_preparation.json").read_text(encoding="utf-8"))
    documents = json.loads((prepared_dir / "fairytale/documents.json").read_text(encoding="utf-8"))
    assert len(payload["questions"]) == 3
    assert {question["split"] for question in payload["questions"]} == {"train", "val", "test"}
    assert len({question["id"] for question in payload["questions"]}) == 3
    assert summary["questions"] == 3
    assert summary["unique_contexts"] == 1
    assert summary["new_model_api_calls"] == 0
    assert summary["upstream_revision"] == "synthetic-fixed-commit"
    assert len(documents) == 1
    assert set(documents[0]["splits"]) == {"train", "val", "test"}
