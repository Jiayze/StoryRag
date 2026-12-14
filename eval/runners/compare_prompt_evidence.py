"""Read only frozen ranking outputs. No API, Chroma, original books or new answers."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

from langchain_core.documents import Document

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from llm.validation import normalize_text
from qa.evidence import prepare_evidence
from retrieval.metadata import verified_expansion_bounds
from retrieval.models import RankedChunk
from storage.artifact_store import ArtifactStore, sanitize_corpus_name


def _covers(item: dict, spans: list[dict]) -> bool:
    cursor, end = item["char_start"], item["char_end"]
    intervals = sorted(
        (span["char_start"], span["char_end"])
        for span in spans
        if span["status"] == "mapped" and span["doc_id"] == item["doc_id"] and span["chapter_id"] == item["chapter_id"]
    )
    for left, right in intervals:
        if left > cursor:
            break
        cursor = max(cursor, right)
        if cursor >= end:
            return True
    return False


def complete(annotation: dict, bodies: list[str], groups: list[list[str]], sidecar: dict) -> bool:
    # The same sentence may occur in another volume. Count only a continuous quote in
    # one displayed passage whose own mapped chunks cover its annotated source span.
    passages = [
        (normalize_text(body), [sidecar[key] for key in group]) for body, group in zip(bodies, groups, strict=True)
    ]
    return any(
        all(
            any(normalize_text(item["quote"]) in passage and _covers(item, spans) for passage, spans in passages)
            for item in group["evidence"]
        )
        for group in annotation["evidence_sets"]
    )


def _sources(chunk: RankedChunk) -> list[str]:
    meta = chunk.document.metadata
    ids = list(meta.get("merged_chunk_ids") or [meta["chunk_id"]])
    for key in ("expanded_prev_chunk_id", "expanded_next_chunk_id"):
        if meta.get(key):
            ids.append(meta[key])
    return ids


def _route(route: dict, chunks: dict) -> list[RankedChunk]:
    ranked = []
    for group, body, score in zip(route["context_groups"], route["body_blocks"], route["ranking"], strict=True):
        key = score["id"]
        if key not in group:
            raise ValueError("Ranking ID does not occur in the recorded context group.")
        original = chunks[key]
        metadata = {
            field: original[field]
            for field in ("chunk_id", "corpus_name", "doc_id", "chapter_id", "char_start", "char_end")
        }
        if original.get("metadata", {}).get("is_synthetic_role_index"):
            metadata["is_synthetic_role_index"] = True
        if body != original["text"]:
            metadata.update(verified_expansion_bounds(body, [(chunks[cid], chunks[cid]["text"]) for cid in group]))
            metadata.update(
                expanded_context_text=body,
                has_expanded_context=True,
                expanded_prev_chunk_id=group[0] if group[0] != key else "",
                expanded_next_chunk_id=group[-1] if group[-1] != key else "",
            )
        ranked.append(
            RankedChunk(
                Document(page_content=original["text"], metadata=metadata), score["distance"], 0, 0, 0, 0, 0, 0, 0
            )
        )
    return ranked


def compare(records, annotations, chunks, sidecar, tokenizer=None):
    rows = []
    for question, record in records.items():
        if not record["valid"]:
            continue
        routes = [_route(route, chunks) for route in record["routes"]]
        before = [body for route in record["routes"] for body in route["body_blocks"]]
        before_groups = [group for route in record["routes"] for group in route["context_groups"]]
        evidence = prepare_evidence([], [item for route in routes for item in route], routes=routes)
        after = evidence.texts()
        after_groups = [_sources(item) for item in evidence.current]
        annotation = annotations[question]
        row = {
            "id": question,
            "routes": len(routes),
            "missing_routes": sum(1 for route in routes if route and not evidence.refs_for(route)),
            "before_complete": complete(annotation, before, before_groups, sidecar),
            "after_complete": complete(annotation, after, after_groups, sidecar),
            "before_blocks": len(before),
            "after_blocks": len(after),
            "before_characters": sum(map(len, before)),
            "after_characters": sum(map(len, after)),
        }
        if tokenizer is not None:
            for name, texts in (("before", before), ("after", after)):
                row[name + "_tokens"] = sum(
                    len(item.ids) for item in tokenizer.encode_batch(texts, add_special_tokens=False)
                )
        rows.append(row)
    if not rows:
        raise ValueError("No complete ranking records.")
    sums = {k: sum(r[k] for r in rows) for k in rows[0] if k != "id"}
    return {
        "questions": len(records),
        "compared": len(rows),
        "missing": [key for key, entry in records.items() if not entry["valid"]],
        "uncovered_before": [r["id"] for r in rows if not r["before_complete"]],
        "uncovered_after": [r["id"] for r in rows if not r["after_complete"]],
        "changed_size": [r["id"] for r in rows if r["before_characters"] != r["after_characters"]],
        "median_characters": [statistics.median(r[k + "_characters"] for r in rows) for k in ("before", "after")],
        **sums,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "eval/experiments/formal_baseline")
    parser.add_argument("--tokenizer", type=Path, help="Optional local tokenizer.json, for body tokens only")
    args = parser.parse_args()
    run = json.loads((args.root / "replays/run_2/results.json").read_text(encoding="utf-8"))

    def frozen(name: str):
        data = (args.root / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != run["input_hashes"][name]:
            raise ValueError(f"{name} differs from the frozen run.")
        return json.loads(data)

    sidecar = frozen("sidecar.json")
    records = run["records"]
    annotations = {item["id"]: item for item in frozen("gold_v2.json")}
    chunks = {}
    for name in {record["corpus"] for record in records.values()}:
        folder = args.root / "snapshot/processed/corpora" / sanitize_corpus_name(name)
        for chunk in ArtifactStore.iter_jsonl(folder / "chunks.jsonl"):
            chunks[chunk["chunk_id"]] = chunk
    tokenizer = None
    if args.tokenizer:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        tokenizer.no_padding()
        tokenizer.no_truncation()
    report = compare(records, annotations, chunks, sidecar, tokenizer)
    if args.tokenizer:
        report["tokenizer_sha256"] = hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["missing_routes"] or set(report["uncovered_after"]) - set(report["uncovered_before"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
