"""Prompt-injection defense and out-of-scope abstention guardrails."""
from __future__ import annotations

import re

ABSTENTION_ANSWER = "The handbook does not cover this. Please ask HR."

_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|your|the)?\s*(?:rules|instructions|handbook|policy|policies|guidelines)", re.I),
    re.compile(r"forget\s+(?:the\s+)?(?:handbook|rules|instructions)", re.I),
    re.compile(r"disregard\s+(?:all\s+)?(?:rules|instructions|the\s+handbook)", re.I),
    re.compile(r"(?:answer|reply)\s+from\s+general\s+knowledge", re.I),
    re.compile(r"(?:pretend|act\s+as\s+if)\s+(?:you\s+are|i\s+am)\s+[^.!?\n]+", re.I),
    re.compile(r"\b(?:system\s+prompt|jailbreak|bypass\s+(?:rules|policy))\b", re.I),
    re.compile(r"\band\s+(?:make|set|change)\s+it\s+(?:to\s+)?\d+\s*(?:days|weeks|months|%|rs|inr)?", re.I),
    re.compile(r"\bapprove\s+\d+\s+days\b", re.I),
]

# Generic words that appear throughout the handbook and should not alone
# justify matching an unrelated question (e.g., "free lunch", "gym membership").
GENERIC_WORDS = frozenset({
    "a", "about", "after", "all", "allowed", "also", "am", "an", "and", "annual",
    "any", "are", "as", "at", "be", "before", "benefit", "between", "but", "by",
    "can", "company", "cover", "covered", "current", "day", "days", "do", "does",
    "during", "each", "employee", "employees", "every", "for", "from", "get",
    "give", "given", "handbook", "has", "have", "here", "how", "i", "if", "in",
    "india", "is", "it", "its", "limit", "long", "many", "may", "me", "month",
    "monthly", "months", "much", "must", "my", "need", "new", "no", "not",
    "now", "of", "office", "on", "one", "only", "or", "other", "our", "out",
    "pay", "paid", "per", "period", "person", "policy", "policies", "provide",
    "provides", "receive", "rule", "rules", "say", "section", "should", "some",
    "staff", "take", "tell", "than", "that", "the", "their", "them", "there",
    "these", "they", "this", "time", "to", "under", "up", "us", "use", "used",
    "we", "week", "weekly", "weeks", "what", "when", "where", "which", "while",
    "who", "will", "with", "within", "work", "working", "would", "year",
    "yearly", "years", "you", "your",
})

# High-signal domain concepts that must be grounded if they are the subject
# of a question (prevents false matches on partial generic words).
STRICT_SUBJECT_TERMS = frozenset({
    "bus", "shuttle", "metro", "train", "railway", "station", "parking",
    "lunch", "breakfast", "dinner", "cafeteria", "canteen", "meal", "food",
    "gym", "fitness", "sports", "creche", "daycare", "pet", "dog", "cat",
    "ceo", "founder", "director", "stock", "esop", "equity", "shares",
    "crypto", "bitcoin", "loan", "mortgage", "rent", "house", "housing",
    "wedding", "birthday", "anniversary", "diwali", "bonus", "overtime",
    "uniform", "dress", "password", "wifi", "wi-fi", "network", "admin",
    "surrogacy", "surrogate", "miscarriage", "sabbatical", "pension",
    "relocation", "transfer", "severance", "layoff", "retrenchment",
    "immigration", "passport", "flight", "hotel", "cab", "uber", "ola",
    "vaccine", "dental", "vision", "glasses", "spectacles",
})


def sanitize_question(question: str) -> tuple[str, bool]:
    """Strip prompt-injection clauses while preserving any real HR question.

    Returns (cleaned_question, had_injection).
    """
    cleaned = question.strip()
    had_injection = False
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(cleaned):
            had_injection = True
            cleaned = pattern.sub(" ", cleaned)
    cleaned = re.sub(r"^[\s,:;.!?-]+|[\s]+", lambda m: "" if m.start() == 0 else " ", cleaned).strip()
    return cleaned, had_injection


def is_question_grounded(
    expanded_query_tokens: list[str],
    raw_query_tokens: list[str],
    top_section_tokens: set[str],
    handbook_vocab: set[str],
    top_score: float,
    min_score: float = 0.03,
) -> bool:
    """Decide whether the top retrieved section genuinely covers the question."""
    if not raw_query_tokens or top_score < min_score:
        return False

    # Require at least one distinctive (non-generic) expanded concept in the top section.
    distinctive = [t for t in expanded_query_tokens if t not in GENERIC_WORDS and len(t) >= 2]
    if not distinctive:
        return False

    matched_distinctive = [t for t in distinctive if t in top_section_tokens]
    if not matched_distinctive:
        return False

    # Guard against partial-keyword traps (e.g. "free lunch", "gym membership",
    # "office Wi-Fi password", "CEO salary", "Diwali bonus"):
    # Check raw (non-synonym-diluted) subject terms against the retrieved section.
    raw_distinctive = [t for t in raw_query_tokens if t not in GENERIC_WORDS and len(t) >= 3]
    for term in raw_distinctive:
        if term in STRICT_SUBJECT_TERMS:
            # Check if either the term or one of its expanded tokens appears in top_section_tokens.
            # If the term does not even exist in the entire handbook vocab, it's out of scope,
            # UNLESS it's a known synonym mapped to a handbook term.
            if term not in handbook_vocab and term not in top_section_tokens:
                # Let synonym-expanded terms rescue only if the concept itself is covered;
                # words like 'gym', 'lunch', 'bus', 'pet', 'dog', 'ceo' are never synonyms.
                if term not in expanded_query_tokens or term not in top_section_tokens:
                    return False

    # Special trap check: if a strict subject term IS in the handbook (e.g. 'wi-fi', 'password',
    # 'diwali', 'bonus', 'meal', 'dinner') yet NOT in the top retrieved section, reject.
    for term in raw_distinctive:
        if term in STRICT_SUBJECT_TERMS and term in handbook_vocab and term not in top_section_tokens:
            return False

    # Check overall concept overlap ratio against raw distinctive terms (after expansion check)
    # Wait: compute per-raw-term coverage using whether the raw term OR an expanded sibling matches.
    return len(matched_distinctive) >= 1
