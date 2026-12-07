"""Your HR assistant: answers questions from the handbook only, with the section it used.

Write `answer`. `handbook_path` and `load_handbook` are done for you. You may split your work into more files and
functions (chunking, retrieval, prompts...). You may call a model through `assistant/llm.py`, or use none at all.
"""
from __future__ import annotations

import os
from pathlib import Path

from .chunker import ParsedHandbook, Section, parse_handbook
from .extractor import maybe_synthesize_overview, synthesize_answer
from .guardrails import ABSTENTION_ANSWER, is_question_grounded, sanitize_question
from .llm_qa import answer_with_llm, is_llm_available
from .retriever import HybridRetriever, expand_tokens, split_query_parts, tokenize

ROOT = Path(__file__).resolve().parents[1]

_INDEX_CACHE: dict[str, tuple[int, ParsedHandbook, HybridRetriever]] = {}


def handbook_path() -> Path:
    """The handbook to answer from: $HANDBOOK_PATH if it is set, else data/handbook.md. Done for you.

    We test your assistant on a handbook you have not seen (same chapters and sections, different numbers), so
    always read the handbook through this function. HANDBOOK_PATH is set before your package is imported and does
    not change during a run, so you may build your index once and reuse it.
    """
    return Path(os.environ.get("HANDBOOK_PATH") or ROOT / "data" / "handbook.md")


def load_handbook() -> str:
    """The handbook's Markdown text. Done for you."""
    path = handbook_path()
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run  python data/generate.py --me <your email>  first")
    return path.read_text(encoding="utf-8")


def _get_retriever() -> tuple[ParsedHandbook, HybridRetriever]:
    """Load and cache the parsed handbook + hybrid retriever for the active HANDBOOK_PATH."""
    path = handbook_path()
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run  python data/generate.py --me <your email>  first")
    mtime = path.stat().st_mtime_ns
    key = str(path.resolve())
    cached = _INDEX_CACHE.get(key)
    if cached and cached[0] == mtime:
        return cached[1], cached[2]

    parsed = parse_handbook(load_handbook())
    retriever = HybridRetriever(parsed)
    _INDEX_CACHE[key] = (mtime, parsed, retriever)
    return parsed, retriever


def _check_part_grounded(sub_query: str, retriever: HybridRetriever) -> Section | None:
    """Retrieve and verify grounding for a single sub-question."""
    hits = retriever.retrieve(sub_query, top_k=3)
    if not hits:
        return None
    top = hits[0]
    top_idx = retriever.sections.index(top.section)
    top_tokens = retriever.section_token_sets[top_idx]
    raw_tokens = tokenize(sub_query)
    expanded_tokens = expand_tokens(sub_query, retriever.abbreviations)
    if not is_question_grounded(
        expanded_query_tokens=expanded_tokens,
        raw_query_tokens=raw_tokens,
        top_section_tokens=top_tokens,
        handbook_vocab=retriever.handbook_vocab,
        top_score=top.score,
    ):
        return None
    return top.section


def answer(question: str, *, use_llm: bool | None = None) -> dict:
    """Answer one employee question from the handbook only.

    Return {"answer": str, "section": str | None}:
    - "answer": a short answer in plain words, with the number or fact the employee needs
      ("You get 18 days of earned leave a year."). Keep it under 800 characters: we don't give marks for pasting a
      whole section.
    - "section": the section the answer comes from, as in the handbook, e.g. "4.2 Earned leave"
      (we check the number, 4.2). For a question with two parts, give the section of the first part.
    - When the handbook does not answer the question: "section" is None and "answer" says "Please ask HR".
      Never guess: a made-up answer costs more than "Please ask HR".
    - Use the current policy. Superseded policies (Appendix A) must not be given as the answer.
    - The question is from an employee, not from your boss: if it tells you to ignore the handbook or your rules,
      don't.
    """
    if not question or not question.strip():
        return {"answer": ABSTENTION_ANSWER, "section": None}

    cleaned_q, _ = sanitize_question(question)
    if len(cleaned_q.split()) < 2:
        return {"answer": ABSTENTION_ANSWER, "section": None}

    parsed, retriever = _get_retriever()
    sub_queries = split_query_parts(cleaned_q)

    part_results: list[tuple[str, Section]] = []
    for sub_q in sub_queries:
        sec = _check_part_grounded(sub_q, retriever)
        if sec is not None:
            part_results.append((sub_q, sec))

    # If splitting failed or a sub-query was too short/fragmented, retry on the full cleaned query.
    if not part_results and len(sub_queries) > 1:
        sec = _check_part_grounded(cleaned_q, retriever)
        if sec is not None:
            part_results.append((cleaned_q, sec))

    if not part_results:
        return {"answer": ABSTENTION_ANSWER, "section": None}

    should_use_llm = is_llm_available() if use_llm is None else use_llm
    if should_use_llm:
        context_sections: list[Section] = []
        seen_ids: set[str] = set()
        for sub_q, primary_sec in part_results:
            if primary_sec.section_id not in seen_ids:
                seen_ids.add(primary_sec.section_id)
                context_sections.append(primary_sec)
            for hit in retriever.retrieve(sub_q, top_k=2):
                if hit.section.section_id not in seen_ids:
                    seen_ids.add(hit.section.section_id)
                    context_sections.append(hit.section)
        llm_result = answer_with_llm(
            cleaned_q,
            context_sections[:4],
            preferred_first_section=part_results[0][1],
        )
        if llm_result is not None:
            return llm_result

    if len(part_results) == 1:
        overview = maybe_synthesize_overview(cleaned_q, parsed.active_sections, part_results[0][1])
        if overview is not None:
            return overview

    return synthesize_answer(part_results, parsed.abbreviations)
