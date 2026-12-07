"""Deterministic table-aware extractive synthesizer for handbook sections."""
from __future__ import annotations

import re

from .chunker import Section
from .retriever import META_INTENT_WORDS, expand_tokens, normalize_token, tokenize

_OVERVIEW_TRIGGERS = frozenset({"structure", "overview", "summary", "breakdown", "type", "types", "kind", "kinds", "list"})

_TABLE_LINE_RE = re.compile(r"^\|.+\|$")
_TABLE_SEP_RE = re.compile(r"^\|[\s|:-]+\|$")
_GRADE_RE = re.compile(r"\b(g[1-4])\b", re.I)
_INR_RE = re.compile(r"₹\s*([\d,]+)")
_PCT_UPLIFT_RE = re.compile(r"(\d+)\s*%\s+higher", re.I)
_METRO_RE = re.compile(r"\b(mumbai|delhi|bengaluru|bangalore)\b", re.I)
_NUMBER_QUESTION_RE = re.compile(
    r"\b(?:how\s+(?:many|much|long|far|often)|what\s+(?:is|are)\s+the\s+(?:\w+\s+){0,3}(?:limit|cost|fee|bonus|allowance|notice|sum|rate|grace|period|cover|coverage|amount|salary|budget|days|hours)|within\s+how)\b",
    re.I,
)
_BOOL_QUESTION_RE = re.compile(r"^(?:can|could|may|am|are|is|do|does|will|should)\b", re.I)


def _format_inr(amount: int) -> str:
    """Format an integer in Indian rupee grouping, e.g. 6000 -> '₹6,000'."""
    s = str(amount)
    if len(s) <= 3:
        return f"₹{s}"
    head, tail = s[:-3], s[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    return "₹" + ",".join(([head] if head else []) + groups + [tail])


def _parse_markdown_tables(body: str) -> tuple[list[dict[str, str]], str]:
    """Extract markdown table rows as dicts and return (rows, prose_without_tables)."""
    rows: list[dict[str, str]] = []
    prose_lines: list[str] = []
    lines = body.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if _TABLE_LINE_RE.match(line) and i + 1 < len(lines) and _TABLE_SEP_RE.match(lines[i + 1].strip()):
            headers = [c.strip() for c in line.strip("|").split("|")]
            i += 2
            while i < len(lines) and _TABLE_LINE_RE.match(lines[i].strip()):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if len(cells) == len(headers):
                    rows.append(dict(zip(headers, cells)))
                i += 1
            continue
        prose_lines.append(lines[i])
        i += 1
    return rows, "\n".join(prose_lines)


def _split_sentences(text: str) -> list[str]:
    """Split prose and bullet lines into clean, standalone candidate statements."""
    candidates: list[str] = []
    for block in text.splitlines():
        line = block.strip()
        if not line:
            continue
        if line.startswith("- "):
            candidates.append(line[2:].strip())
            continue
        # Protect decimal numbers and abbreviations when splitting sentences.
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", line)
        for p in parts:
            cleaned = p.strip()
            # Skip standalone section-guide headers like "How to book travel:".
            if cleaned and not cleaned.endswith(":"):
                candidates.append(cleaned)
    return candidates


def _try_table_answer(question: str, section: Section, rows: list[dict[str, str]]) -> str | None:
    """Produce a precise answer directly from a section's markdown table when applicable."""
    if not rows:
        return None
    q_lower = question.lower()
    headers = list(rows[0].keys())

    # Section 6.2 travel grade table (+ optional Mumbai/Delhi/Bengaluru uplift).
    if "Grade" in headers:
        grade_m = _GRADE_RE.search(question)
        metro_m = _METRO_RE.search(question)
        uplift_m = _PCT_UPLIFT_RE.search(section.body)
        if grade_m:
            target_grade = grade_m.group(1).upper()
            row = next((r for r in rows if r.get("Grade", "").upper() == target_grade), None)
            if row:
                da = row.get("Daily allowance", "")
                hotel = row.get("Hotel limit per night", "")
                who = row.get("Who", "")
                if "hotel" in q_lower or "stay" in q_lower or "accommodation" in q_lower:
                    inr_m = _INR_RE.search(hotel)
                    if metro_m and uplift_m and inr_m:
                        base_val = int(inr_m.group(1).replace(",", ""))
                        pct = int(uplift_m.group(1))
                        uplifted = base_val * (100 + pct) // 100
                        city = metro_m.group(1).title()
                        return (
                            f"For grade {target_grade} in {city}, the hotel limit is {_format_inr(uplifted)} "
                            f"per night (the base limit is {hotel}, and limits in Mumbai, Delhi and Bengaluru "
                            f"are {pct}% higher)."
                        )
                    return f"For grade {target_grade} ({who}), the hotel limit is {hotel} per night."
                if "daily" in q_lower or "allowance" in q_lower or "food" in q_lower:
                    return f"For grade {target_grade} ({who}), the daily allowance is {da} per night."
                return f"For grade {target_grade} ({who}), the daily allowance is {da} and the hotel limit is {hotel} per night."

        # General travel-limit question without a specific grade: summarize all grades cleanly.
        if "hotel" in q_lower or "daily" in q_lower or "allowance" in q_lower or "limit" in q_lower:
            pct_note = f" (hotel limits are {uplift_m.group(1)}% higher in Mumbai, Delhi and Bengaluru)" if uplift_m else ""
            parts = [
                f"{r['Grade']}: DA {r['Daily allowance']}, hotel {r['Hotel limit per night']}"
                for r in rows
            ]
            return "Domestic travel limits per night — " + "; ".join(parts) + pct_note + "."

    # Section 8.1 Notice period table: match explicit status, grade, or summarize all rows.
    if "Notice period" in headers:
        grade_m = _GRADE_RE.search(question)
        if grade_m:
            g = grade_m.group(1).upper()
            target_key = "manager" if g == "G4" else "confirmed"
            row = next((r for r in rows if target_key in r.get("Status", "").lower()), None)
            if row:
                return f"{row['Status']}: {row['Notice period']}."

        q_tokens = set(expand_tokens(question))
        best_row: dict[str, str] | None = None
        best_overlap = 0
        for row in rows:
            row_tokens = set(tokenize(" ".join(row.values())))
            overlap = len(q_tokens & row_tokens)
            if overlap > best_overlap:
                best_overlap = overlap
                best_row = row

        if best_row and any(k in q_lower for k in ("probation", "confirmed", "manager")):
            return f"{best_row['Status']}: {best_row['Notice period']}."
        return "Notice periods — " + "; ".join(f"{r['Status']}: {r['Notice period']}" for r in rows) + "."

    return None


def _score_sentence(sentence: str, q_tokens: set[str], q_raw: str) -> float:
    """Score one sentence for relevance to the query."""
    s_tokens = set(tokenize(sentence))
    if not s_tokens:
        return 0.0
    overlap = len(q_tokens & s_tokens)
    if overlap == 0:
        return 0.0

    score = float(overlap) + 2.0 * (overlap / max(1, len(q_tokens) ** 0.5))
    if _NUMBER_QUESTION_RE.search(q_raw) and re.search(r"\d", sentence):
        score += 2.2
        if "₹" in sentence or re.search(r"\b(?:days?|weeks?|months?|years?|hours?|km|%)\b", sentence, re.I):
            score += 0.8
    if _BOOL_QUESTION_RE.search(q_raw) and re.search(r"\b(not|never|cannot|allowed|only|must|may|except)\b", sentence, re.I):
        score += 0.8
    # Slightly downweight worked examples unless the query asks for an example/calculation.
    if sentence.lower().startswith("example:") and "example" not in q_raw.lower():
        score -= 1.5
    if sentence.lower().startswith("this replaces ") or "appendix a" in sentence.lower():
        score -= 1.5
    return score


def extract_from_section(
    question: str,
    section: Section,
    abbreviations: dict[str, str] | None = None,
    max_sentences: int = 2,
) -> str:
    """Extract a concise, grounded answer from a single handbook section."""
    rows, prose = _parse_markdown_tables(section.body)
    table_ans = _try_table_answer(question, section, rows)
    if table_ans:
        return table_ans[:780]

    sentences = _split_sentences(prose)
    if not sentences and rows:
        sentences = ["; ".join(f"{k}: {v}" for k, v in r.items()) + "." for r in rows]

    q_tokens = {normalize_token(t) for t in expand_tokens(question, abbreviations)}
    scored = [(idx, _score_sentence(sent, q_tokens, question), sent) for idx, sent in enumerate(sentences)]
    scored.sort(key=lambda item: item[1], reverse=True)

    chosen = [item for item in scored[:max_sentences] if item[1] > 0]
    if not chosen and sentences:
        chosen = [(0, 0.0, sentences[0])]
    chosen.sort(key=lambda item: item[0])

    result = " ".join(item[2] for item in chosen).strip()
    if len(result) > 780:
        result = result[:777].rsplit(" ", 1)[0].rstrip(",;:") + "..."
    return result


def synthesize_answer(
    part_results: list[tuple[str, Section]],
    abbreviations: dict[str, str] | None = None,
) -> dict:
    """Combine one or more retrieved (sub-question, section) pairs into final dict."""
    primary_section = part_results[0][1]
    if len(part_results) == 1:
        ans = extract_from_section(part_results[0][0], primary_section, abbreviations, max_sentences=2)
        return {"answer": ans, "section": primary_section.label}

    # If both parts resolve to the same section, extract jointly from that section.
    if all(sec.section_id == primary_section.section_id for _, sec in part_results):
        combined_q = " ".join(q for q, _ in part_results)
        ans = extract_from_section(combined_q, primary_section, abbreviations, max_sentences=3)
        return {"answer": ans, "section": primary_section.label}

    snippets: list[str] = []
    seen_sections: set[str] = set()
    for sub_q, sec in part_results:
        if sec.section_id in seen_sections:
            continue
        seen_sections.add(sec.section_id)
        snippets.append(extract_from_section(sub_q, sec, abbreviations, max_sentences=1))

    combined = " ".join(snippets).strip()
    if len(combined) > 780:
        combined = combined[:777].rsplit(" ", 1)[0].rstrip(",;:") + "..."
    return {"answer": combined, "section": primary_section.label}


def maybe_synthesize_overview(question: str, all_active_sections: list[Section], top_section: Section) -> dict | None:
    """Summarize a multi-section chapter when the user asks for an overview/structure/types."""
    q_tokens = set(tokenize(question))
    if not (q_tokens & _OVERVIEW_TRIGGERS):
        return None

    domain_q = {t for t in q_tokens if t not in META_INTENT_WORDS and len(t) >= 3}
    # If a specific section title already uniquely matches a domain term (e.g., "salary structure",
    # "casual leave", "earned leave"), return that specific section instead of a chapter summary.
    top_title_domain = {t for t in tokenize(top_section.title) if t not in META_INTENT_WORDS and len(t) >= 3}
    chapter_secs = [s for s in all_active_sections if s.chapter_num == top_section.chapter_num]
    if len(chapter_secs) < 3:
        return None

    # Check if the domain query words mainly match the chapter topic rather than a single sub-section.
    matching_secs = [
        s for s in chapter_secs
        if {t for t in tokenize(s.title) if t not in META_INTENT_WORDS} & domain_q
    ]
    if len(matching_secs) <= 1 and (top_title_domain & domain_q):
        return None

    # Prefer the main policy chapter when a topic spans a rules chapter + a kinds chapter
    # (e.g., Chapter 3 "Leave: general rules" vs Chapter 4 "Kinds of leave").
    chap_title_tokens = set(tokenize(top_section.chapter_title))
    if not (chap_title_tokens & domain_q):
        return None

    bullets: list[str] = []
    for sec in chapter_secs:
        _, prose = _parse_markdown_tables(sec.body)
        sents = _split_sentences(prose)
        first = sents[0] if sents else sec.title
        if len(first) > 130:
            first = first[:127].rsplit(" ", 1)[0].rstrip(",;:") + "..."
        bullets.append(f"{sec.label}: {first}")

    summary = f"{top_section.chapter_title} — " + " ".join(bullets)
    if len(summary) > 780:
        # Keep as many complete section entries as fit under 780 characters.
        kept: list[str] = []
        prefix = f"{top_section.chapter_title} — "
        cur_len = len(prefix)
        for item in bullets:
            if cur_len + len(item) + 1 > 775:
                break
            kept.append(item)
            cur_len += len(item) + 1
        summary = prefix + " ".join(kept)

    return {"answer": summary, "section": chapter_secs[0].label}
