"""独立重算完整产物的坐标、预算、覆盖、统计及回答冻结范围；不调用服务。"""

import hashlib
import importlib.util
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
MODELS = OUT.parent / "public_story_models"
ANSWERS = OUT.parent / "public_story_answers"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def union(intervals):
    result = []
    for lo, hi in sorted(intervals):
        if result and lo <= result[-1][1]:
            result[-1] = (result[-1][0], max(hi, result[-1][1]))
        else:
            result.append((lo, hi))
    return result


def measure(question, selected):
    selected = union(selected)
    best = 0.0
    for group in question["gold_evidence_sets"]:
        gold = union((s["char_start"], s["char_end"]) for s in group)
        total = sum(hi - lo for lo, hi in gold)
        covered = sum(max(0, min(hi, end) - max(lo, start))
                      for lo, hi in gold for start, end in selected)
        if total:
            best = max(best, covered / total)
    return {"coverage": best, "any": best > 0, "full": best == 1}


def close(left, right):
    assert math.isclose(left, right, abs_tol=1e-12), (left, right)


contexts, results = read(OUT / "contexts.json"), read(OUT / "results.json")
manifest, inputs = read(MODELS / "manifest.json"), read(MODELS / "inputs.json")
assert sha(MODELS / "inputs.json") == manifest["inputs_sha256"]
assert sha(MODELS / "gold.json") == manifest["gold_sha256"]
assert contexts["complete"] is True and results["complete"] is True
assert contexts["source_manifest_sha256"] == sha(MODELS / "manifest.json")
gold = read(MODELS / "gold.json")
questions = {q["id"]: q for q in gold["questions"]}
chunks = {c["id"]: c for size in ("800", "1200") for c in inputs["chunks"][size]}
del inputs
sources = contexts["sources"]
assert len(questions) == 991 and len(sources) == 200
for chunk in chunks.values():
    assert sources[chunk["story_id"]][chunk["char_start"]:chunk["char_end"]] == chunk["text"]

grouped, segment_count = defaultdict(list), 0
for row in contexts["rows"]:
    q = questions[row["id"]]
    assert all(row[k] == q[k] for k in ("story_id", "length_bucket"))
    segments = [(s["char_start"], s["char_end"]) for s in row["segments"]]
    assert all(0 <= lo < hi <= len(sources[row["story_id"]]) for lo, hi in segments)
    used = sum(hi - lo for lo, hi in segments)
    unique = sum(hi - lo for lo, hi in union(segments))
    assert used == row["actual_body_chars"] <= row["budget"]
    assert unique == row["unique_source_chars"]
    if row["mode"] != "baseline":
        assert used == unique
    for segment in row["segments"]:
        for member in segment["member_ids"]:
            chunk = chunks[member]
            assert chunk["story_id"] == row["story_id"]
            assert segment["char_start"] <= chunk["char_start"] < chunk["char_end"] <= segment["char_end"]
    for metric, value in measure(q, segments).items():
        close(row["metrics"][metric], value)
    grouped[(row["config"], row["mode"], row["budget"])].append(row)
    segment_count += len(segments)
assert len(grouped) == 36 and len(contexts["rows"]) == 35676
for summary in results["summaries"]:
    rows = grouped[(summary["config"], summary["mode"], summary["budget"])]
    assert len(rows) == len({r["id"] for r in rows}) == 991
    for metric in ("coverage", "full", "any"):
        by_story = defaultdict(list)
        for row in rows:
            by_story[row["story_id"]].append(row["metrics"][metric])
        close(summary[metric]["micro"], statistics.mean(r["metrics"][metric] for r in rows))
        close(summary[metric]["macro"], statistics.mean(statistics.mean(v) for v in by_story.values()))
    for field in ("actual_body_chars", "unique_source_chars"):
        close(summary[field]["mean"], statistics.mean(r[field] for r in rows))
        close(summary[field]["median"], statistics.median(r[field] for r in rows))
eligible = [s for s in results["summaries"] if s["budget"] == 8000]
winner = min(eligible, key=lambda s: (-s["coverage"]["macro"], -s["full"]["macro"],
             ("baseline", "dedup", "window200", "neighbors").index(s["mode"]),
             1200 if s["config"] == "raw1200" else 800,
             ("raw800", "light800", "raw1200").index(s["config"])))
assert contexts["candidate"] == {k: winner[k] for k in ("config", "mode")}

# 全部比较共享相同的整context重采样；按篇幅档保留故事数量。
stories_by_bucket = defaultdict(list)
for story in sorted(sources):
    bucket = next(q["length_bucket"] for q in questions.values() if q["story_id"] == story)
    stories_by_bucket[bucket].append(story)
rng = random.Random(20261004)
draws = {b: np.array([rng.choices(range(len(v)), k=len(v)) for _ in range(10000)])
         for b, v in sorted(stories_by_bucket.items())}
family_count = 0
for comparison in results["comparisons"]:
    budget = comparison["budget"]
    baseline = {r["id"]: r for r in grouped[("raw800", "neighbors", budget)]}
    variant = grouped[(comparison["config"], comparison["mode"], budget)]
    differences = defaultdict(list)
    for row in variant:
        differences[row["story_id"]].append(row["metrics"]["coverage"] - baseline[row["id"]]["metrics"]["coverage"])
    sums, counts, means = np.zeros(10000), np.zeros(10000), np.zeros(10000)
    for bucket, stories in sorted(stories_by_bucket.items()):
        values = np.array([(sum(differences[s]), len(differences[s]), statistics.mean(differences[s])) for s in stories])
        sampled = values[draws[bucket]].sum(axis=1)
        sums += sampled[:, 0]
        counts += sampled[:, 1]
        means += sampled[:, 2]
    micro, macro = sums / counts, means / 200
    close(comparison["micro_delta"], sum(sum(v) for v in differences.values()) / 991)
    close(comparison["macro_delta"], statistics.mean(statistics.mean(v) for v in differences.values()))
    assert np.allclose(comparison["micro_ci95"], np.quantile(micro, [0.025, 0.975]), atol=1e-12, rtol=0)
    assert np.allclose(comparison["macro_ci95"], np.quantile(macro, [0.025, 0.975]), atol=1e-12, rtol=0)
    if budget == 8000:
        assert comparison["family_comparisons"] == 11
        assert np.allclose(comparison["macro_ci_family95"], np.quantile(macro, [0.05 / 22, 1 - 0.05 / 22]), atol=1e-12, rtol=0)
        family_count += 1
    else:
        assert "macro_ci_family95" not in comparison
assert len(results["comparisons"]) == 33 and family_count == 11

# 回答外发范围只从原文、原问题和原应用提示构成，gold只留在本地。
answer_manifest, answer_inputs = read(ANSWERS / "manifest.json"), read(ANSWERS / "inputs.json")
assert sha(ANSWERS / "inputs.json") == answer_manifest["inputs_sha256"]
assert sha(ANSWERS / "gold.json") == answer_manifest["gold_sha256"]
assert sha(OUT / "contexts.json") == answer_manifest["source_contexts_sha256"]
assert read(ANSWERS / "gold.json") == gold
spec = importlib.util.spec_from_file_location("audit_pure_prompts", ROOT / "llm/prompts.py")
prompts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prompts)
unique, answer_groups = {}, defaultdict(dict)
for row in answer_inputs["rows"]:
    pieces = [sources[row["story_id"]][s["char_start"]:s["char_end"]] for s in row["segments"]]
    assert all(s["text"] == piece for s, piece in zip(row["segments"], pieces))
    assert sum(map(len, pieces)) == row["actual_body_chars"] <= row["budget"]
    assert row["context_text"] == "\n\n".join(pieces)
    assert row["question"] == questions[row["id"]]["question"]
    assert row["messages"] == prompts.build_answer_messages(context_text=row["context_text"], question=row["question"])
    assert not {"gold_answer", "gold_answers", "gold_evidence", "gold_evidence_sets"}.intersection(row)
    payload = [answer_manifest["endpoint"], answer_manifest["model"], row["messages"], answer_manifest["params"]]
    assert row["cache_key"] == hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    assert row["input_chars"] == sum(len(m["content"]) for m in row["messages"])
    assert row["id"] not in answer_groups[row["config"]]
    answer_groups[row["config"]][row["id"]] = row
    unique[row["cache_key"]] = row
assert len(answer_inputs["rows"]) == 3964 and len(unique) == answer_manifest["unique_payloads"] == 2833
assert sum(r["input_chars"] for r in unique.values()) == answer_manifest["max_input_chars"] == 44108220
assert answer_manifest["max_output_tokens_total"] == len(unique) * 2048 == 5801984
assert all(set(group) == set(questions) for group in answer_groups.values())
for qid in questions:
    assert answer_groups["baseline8k"][qid]["cache_key"] == answer_groups["candidate8k"][qid]["cache_key"]
assert not (ANSWERS / "attempts.json").exists() and read(ANSWERS / "approval.json")["approved"] is False
audit = {"questions": 991, "contexts": 200, "rows": 35676, "source_chunks": len(chunks),
         "segments": segment_count, "ordinary_intervals": 66, "family_intervals": 11,
         "candidate": contexts["candidate"], "answer_rows": 3964, "unique_answer_payloads": len(unique),
         "answer_input_chars": 44108220, "baseline_candidate8k_identical_questions": 991,
         "new_api_calls": 0, "answer_authorized": False}
(OUT / "full_artifact_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(audit, ensure_ascii=False))
