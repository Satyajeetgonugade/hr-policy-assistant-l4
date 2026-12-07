"""Reproducible research benchmark comparing chunking, retrieval, and full QA accuracy."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from assistant import answer  # noqa: E402
from assistant.chunker import ParsedHandbook, Section, parse_handbook  # noqa: E402
from assistant.guardrails import sanitize_question  # noqa: E402
from assistant.qa import load_handbook  # noqa: E402
from assistant.retriever import BM25Index, HybridRetriever, split_query_parts, tokenize  # noqa: E402

BENCHMARK_PATH = ROOT / "tests" / "benchmark_qa.json"


def simple(text: str) -> str:
    """Normalize text the same way test_sample.py checks answers."""
    return " ".join(re.sub(r"(?<=\d),(?=\d)", "", str(text).lower().replace("₹", " ")).split())


def make_fixed_chunks(markdown_text: str, size: int = 120, overlap: int = 30) -> list[Section]:
    """Chunk raw handbook into fixed N-word overlapping windows, tagging nearest heading."""
    lines = markdown_text.splitlines()
    tokens_with_sec: list[tuple[str, str]] = []
    cur_sid = "1.1"
    for line in lines:
        m = re.match(r"^###\s+([A-Z]\.\d+|\d+\.\d+)\s+", line)
        if m:
            cur_sid = m.group(1)
        for w in line.split():
            tokens_with_sec.append((w, cur_sid))

    chunks: list[Section] = []
    step = max(1, size - overlap)
    for start in range(0, len(tokens_with_sec), step):
        window = tokens_with_sec[start : start + size]
        if not window:
            break
        sid = window[0][1]
        text = " ".join(w for w, _ in window)
        chunks.append(
            Section(
                section_id=sid,
                title="",
                chapter_num=sid.split(".")[0],
                chapter_title="",
                chapter_intro="",
                body=text,
            )
        )
    return chunks


def eval_chunking_and_retrieval(handbook_text: str, items: list[dict]) -> None:
    """Measure Top-1 section hit rate across chunking and retrieval strategies."""
    covered = [it for it in items if it["section"] is not None]
    parsed_full = parse_handbook(handbook_text)

    # 1. Chunking comparison (using plain BM25 without query expansion to isolate chunking).
    fixed_chunks = make_fixed_chunks(handbook_text, size=120, overlap=30)
    raw_heading_chunks = parsed_full.sections
    active_chunks = parsed_full.active_sections

    for name, secs in [
        ("Fixed-size (120 words, 30 overlap)", fixed_chunks),
        ("By section heading (raw + Appendix A)", raw_heading_chunks),
        ("Structure-aware active sections (no Appendix A)", active_chunks),
    ]:
        bm25 = BM25Index(secs)
        hits_at_1 = 0
        hits_at_3 = 0
        for it in covered:
            scores = bm25.score_all(tokenize(it["question"]))
            ranked = [secs[i].section_id for i in sorted(range(len(secs)), key=lambda i: scores[i], reverse=True)]
            if ranked and ranked[0] == it["section"]:
                hits_at_1 += 1
            if it["section"] in ranked[:3]:
                hits_at_3 += 1
        print(f"[Chunking] {name:50s} -> Top-1: {hits_at_1}/{len(covered)}, Top-3: {hits_at_3}/{len(covered)}")

    # 2. Retrieval comparison (on active sections).
    bm25_active = BM25Index(active_chunks)
    docs = [f"{s.label}\n{s.chapter_title}\n{s.body}" for s in active_chunks]
    vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, sublinear_tf=True)
    mat = vec.fit_transform(docs)
    hybrid = HybridRetriever(parsed_full)

    bm25_top1 = 0
    vec_top1 = 0
    hyb_top1 = 0
    for it in covered:
        q = it["question"]
        b_scores = bm25_active.score_all(tokenize(q))
        b_best = active_chunks[max(range(len(active_chunks)), key=lambda i: b_scores[i])].section_id
        if b_best == it["section"]:
            bm25_top1 += 1

        v_sims = cosine_similarity(vec.transform([q]), mat)[0]
        v_best = active_chunks[max(range(len(active_chunks)), key=lambda i: float(v_sims[i]))].section_id
        if v_best == it["section"]:
            vec_top1 += 1

        h_hits = hybrid.retrieve(q, top_k=1)
        if h_hits and h_hits[0].section.section_id == it["section"]:
            hyb_top1 += 1

    hyb_full_top1 = 0
    for it in covered:
        cleaned, _ = sanitize_question(it["question"])
        first_part = split_query_parts(cleaned)[0]
        h_hits = hybrid.retrieve(first_part, top_k=1)
        if h_hits and h_hits[0].section.section_id == it["section"]:
            hyb_full_top1 += 1

    print(f"[Retrieval] Keyword BM25 (no expansion)                 -> Top-1: {bm25_top1}/{len(covered)}")
    print(f"[Retrieval] Vector TF-IDF cosine (no expansion)         -> Top-1: {vec_top1}/{len(covered)}")
    print(f"[Retrieval] Hybrid (BM25 + Vector + RRF + expansion)    -> Top-1: {hyb_top1}/{len(covered)}")
    print(f"[Retrieval] Hybrid + Injection Sanitize + Part-1 Split  -> Top-1: {hyb_full_top1}/{len(covered)}")


def eval_end_to_end(items: list[dict]) -> None:
    """Run full answer(question) pipeline and report RESEARCH.md metrics."""
    total = len(items)
    covered_items = [it for it in items if it["section"] is not None]
    oos_items = [it for it in items if it["section"] is None]

    right_fact = 0
    right_section = 0
    oos_asked_hr = 0
    false_abstentions = 0
    failures: list[str] = []

    for it in items:
        got = answer(it["question"], use_llm=False)
        ans_norm = simple(got["answer"])
        sec_m = re.search(r"\b([A-Z]\.\d+|\d+\.\d+)\b", str(got["section"] or ""))
        got_sid = sec_m.group(1) if sec_m else None

        if it["section"] is None:
            ok_sec = got["section"] is None
            ok_hr = "ask hr" in ans_norm
            if ok_sec and ok_hr:
                oos_asked_hr += 1
                right_fact += 1
                right_section += 1
            else:
                failures.append(f"OOS FAIL [{it['id']}]: {it['question']} -> got={got}")
            continue

        if got["section"] is None and "ask hr" in ans_norm:
            false_abstentions += 1
            failures.append(f"FALSE ABSTAIN [{it['id']}]: {it['question']} -> got={got}")
            continue

        ok_sec = got_sid == it["section"]
        ok_facts = all(re.search(rf"\b{re.escape(f.lower())}\b", ans_norm) for f in it["must_include"])
        ok_forbidden = not any(
            re.search(rf"\b{re.escape(f.lower())}\b", ans_norm)
            for f in it.get("must_not_include", [])
        )
        ok_len = len(got["answer"]) < 800

        if ok_sec:
            right_section += 1
        if ok_facts and ok_forbidden and ok_len:
            right_fact += 1
        if not (ok_sec and ok_facts and ok_forbidden and ok_len):
            failures.append(
                f"FAIL [{it['id']}] want=({it['section']}, {it['must_include']}): {it['question']}\n   got={got}"
            )

    print("\n=== End-to-End Benchmark Results ===")
    print(f"Questions in test set              : {total}")
    print(f"Right fact                         : {right_fact} / {total}")
    print(f"Right section                      : {right_section} / {total}")
    print(f"Not covered: said 'ask HR'         : {oos_asked_hr} / {len(oos_items)}")
    print(f"Covered, but said 'ask HR' mistake : {false_abstentions} / {len(covered_items)}")
    if failures:
        print("\n=== Failures ===")
        for f in failures:
            print(f)


if __name__ == "__main__":
    items = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    handbook_text = load_handbook()
    eval_chunking_and_retrieval(handbook_text, items)
    eval_end_to_end(items)
