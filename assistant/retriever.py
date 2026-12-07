"""Hybrid retrieval (BM25 + TF-IDF n-gram cosine + RRF) with synonym & multi-part support."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .chunker import ParsedHandbook, Section

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[./-][a-z0-9]+)*")
_SECTION_REF_RE = re.compile(r"\b(\d+\.\d+)\b")

# Domain synonyms/paraphrases mapped to canonical handbook vocabulary.
SYNONYMS: dict[str, tuple[str, ...]] = {
    "ram": ("memory", "gb", "laptop"),
    "developer": ("software", "engineer", "data"),
    "developers": ("software", "engineers", "data"),
    "coder": ("software", "engineer"),
    "programmer": ("software", "engineer"),
    "badge": ("id", "card", "access"),
    "freelance": ("outside", "work", "freelancing", "conflict"),
    "freelancing": ("outside", "work", "conflict"),
    "moonlighting": ("outside", "work", "freelancing"),
    "resign": ("resignation", "notice", "period", "leaving"),
    "resigning": ("resignation", "notice", "period"),
    "quit": ("resignation", "notice", "period", "leaving"),
    "wfh": ("work", "home", "hybrid"),
    "remote": ("work", "home", "fully", "remotely"),
    "remotely": ("work", "home", "fully"),
    "accommodation": ("hotel", "stay", "limit"),
    "lodging": ("hotel", "stay", "limit"),
    "reimburse": ("claim", "reimbursed", "expense", "allowance"),
    "reimbursement": ("claim", "reimbursed", "expense", "allowance"),
    "file": ("submit", "claim"),
    "credited": ("paid", "salary", "bank", "account"),
    "kids": ("children", "child"),
    "kid": ("child", "children"),
    "mother": ("parents",),
    "father": ("parents",),
    "mom": ("parents",),
    "dad": ("parents",),
    "cell": ("mobile", "phone"),
    "telephone": ("mobile", "phone"),
    "cab": ("taxi", "auto-rickshaw", "transport"),
    "bike": ("two-wheeler", "vehicle"),
    "scooter": ("two-wheeler", "vehicle"),
    "appraisal": ("performance", "review", "rating"),
    "raise": ("performance", "review", "salary"),
    "doctor": ("medical", "certificate"),
    "sick": ("sick", "illness", "medical"),
    "vacation": ("earned", "leave"),
    "pto": ("earned", "leave", "casual"),
    "fired": ("dismissal", "ends", "employment", "notice"),
    "termination": ("dismissal", "ends", "employment", "notice"),
    "stipend": ("allowance",),
    "mileage": ("km", "kilometre", "vehicle"),
    "kilometre": ("km",),
    "kilometer": ("km",),
    "km": ("kilometre",),
    "marriage": ("marriage", "wedding"),
    "wedding": ("marriage",),
    "checkup": ("check-up", "health"),
    "counseling": ("counselling", "assistance", "eap"),
    "counselling": ("assistance", "eap"),
    "therapy": ("counselling", "assistance"),
    "mental": ("counselling", "assistance", "wellbeing"),
    "advance": ("before", "days", "prior"),
    "far": ("advance", "before", "days", "km"),
    "coverage": ("sum", "insured", "insurance", "cover"),
    "cover": ("insured", "insurance", "coverage"),
    "payout": ("paid", "settlement", "encash"),
    "relocation": ("another", "city", "deputation"),
    "severance": ("full", "final", "settlement", "notice"),
    "comp-off": ("compensatory", "off"),
    "compoff": ("compensatory", "off"),
    "pf": ("provident", "fund"),
    "da": ("daily", "allowance"),
    "eap": ("employee", "assistance", "programme"),
    "fnf": ("full", "final", "settlement"),
    "posh": ("harassment", "internal", "committee"),
}

_SPLIT_PATTERNS = [
    re.compile(r"\?\s*(?:also|and)\s+", re.I),
    re.compile(r";\s*(?:also\s+)?", re.I),
    re.compile(r",?\s+and\s+(?=(?:what|how|when|where|can|could|do|does|is|are|will|must|should|if)\b)", re.I),
]

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for",
    "from", "how", "i", "if", "in", "is", "it", "me", "my", "of", "on", "or",
    "the", "their", "them", "they", "this", "to", "us", "we", "what", "when",
    "where", "which", "who", "with", "you", "your", "give",
})

# Generic meta/overview words describe *how* the user wants information, not the topic itself.
META_INTENT_WORDS = frozenset({
    "structure", "overview", "summary", "breakdown", "type", "types",
    "kind", "kinds", "detail", "details", "list", "info", "information",
    "policy", "policies", "rule", "rules", "guideline", "guidelines",
})


def normalize_token(tok: str) -> str:
    """Lightweight deterministic normalization for English HR vocabulary."""
    tok = tok.lower().strip(".-")
    if len(tok) <= 3:
        return tok
    if tok.endswith("ies") and len(tok) > 4:
        return tok[:-3] + "y"
    if tok.endswith("ing") and len(tok) > 5:
        base = tok[:-3]
        return base + ("e" if base.endswith(("v", "c", "s", "z")) else "")
    if tok.endswith("ed") and len(tok) > 4:
        return tok[:-1] if tok.endswith(("ied", "ated", "ised", "ized", "ved")) else tok[:-2]
    if tok.endswith("s") and not tok.endswith(("ss", "us", "is")) and len(tok) > 3:
        return tok[:-1]
    return tok


def tokenize(text: str) -> list[str]:
    """Tokenize text into normalized alphanumeric terms."""
    out: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        out.append(raw)
        norm = normalize_token(raw)
        if norm != raw:
            out.append(norm)
    return out


def expand_tokens(text: str, abbreviations: dict[str, str] | None = None) -> list[str]:
    """Tokenize and expand query with Appendix B abbreviations and HR synonyms."""
    raw_terms = _TOKEN_RE.findall(text.lower())
    expanded: list[str] = []
    seen: set[str] = set()

    def add(term: str) -> None:
        for t in (term, normalize_token(term)):
            if t and t not in seen:
                seen.add(t)
                expanded.append(t)

    for term in raw_terms:
        add(term)
        norm = normalize_token(term)
        for key in (term, norm):
            if abbreviations and key in abbreviations:
                for part in _TOKEN_RE.findall(abbreviations[key]):
                    add(part)
            if key in SYNONYMS:
                for syn in SYNONYMS[key]:
                    add(syn)
    return expanded


def split_query_parts(question: str) -> list[str]:
    """Split a two-part question into constituent sub-questions when applicable."""
    q = question.strip()
    for pat in _SPLIT_PATTERNS:
        parts = [p.strip(" ?.,;") for p in pat.split(q, maxsplit=1) if p.strip(" ?.,;")]
        if len(parts) == 2 and len(parts[0].split()) >= 3 and len(parts[1].split()) >= 3:
            return parts
    return [q]


@dataclass(frozen=True)
class RetrievalHit:
    """One ranked handbook section with hybrid score."""

    section: Section
    score: float
    bm25_score: float
    vector_score: float


class BM25Index:
    """Okapi BM25 retriever with separate section-title, chapter-title, and body weights."""

    def __init__(self, sections: list[Section], k1: float = 1.4, b: float = 0.65) -> None:
        self.sections = sections
        self.k1 = k1
        self.b = b
        self.sec_title_tokens = [tokenize(s.title) for s in sections]
        self.chap_title_tokens = [tokenize(s.chapter_title) for s in sections]
        self.body_tokens = [tokenize(s.body) for s in sections]
        self.doc_freqs: Counter[str] = Counter()
        self.doc_lens: list[float] = []
        self.tf_maps: list[Counter[str]] = []

        for st_toks, ct_toks, b_toks in zip(self.sec_title_tokens, self.chap_title_tokens, self.body_tokens):
            combined = Counter()
            for t in st_toks:
                combined[t] += 3.5
            for t in ct_toks:
                combined[t] += 0.6
            for t in b_toks:
                combined[t] += 1.0
            self.tf_maps.append(combined)
            self.doc_lens.append(sum(combined.values()))
            for term in combined:
                self.doc_freqs[term] += 1

        self.n_docs = len(sections)
        self.avgdl = (sum(self.doc_lens) / self.n_docs) if self.n_docs else 1.0

    def score_all(self, query_tokens: list[str]) -> list[float]:
        """Compute BM25 scores across all indexed sections."""
        scores = [0.0] * self.n_docs
        unique_q = [t for t in dict.fromkeys(query_tokens) if t not in _STOPWORDS]
        has_domain_terms = any(t not in META_INTENT_WORDS for t in unique_q)
        for term in unique_q:
            df = self.doc_freqs.get(term, 0)
            if df == 0:
                continue
            weight = 0.25 if (has_domain_terms and term in META_INTENT_WORDS) else 1.0
            idf = math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
            for idx, tf_map in enumerate(self.tf_maps):
                tf = tf_map.get(term, 0.0)
                if tf == 0.0:
                    continue
                dl = self.doc_lens[idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                scores[idx] += weight * idf * (tf * (self.k1 + 1.0)) / denom
        return scores


class HybridRetriever:
    """Combines BM25 keyword retrieval and TF-IDF word+char vector similarity via RRF."""

    def __init__(self, parsed: ParsedHandbook) -> None:
        self.parsed = parsed
        self.sections = parsed.active_sections
        self.abbreviations = parsed.abbreviations
        self.superseded_map = parsed.superseded_map

        self.bm25 = BM25Index(self.sections)
        docs = [f"{s.label}\n{s.label}\n{s.body}" for s in self.sections]
        self.word_vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, sublinear_tf=True)
        self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True, sublinear_tf=True)
        self.word_matrix = self.word_vec.fit_transform(docs)
        self.char_matrix = self.char_vec.fit_transform(docs)

        self.section_token_sets = [set(tokenize(s.search_text)) for s in self.sections]
        self.title_token_sets = [
            {t for t in tokenize(s.title) if t not in _STOPWORDS and t not in META_INTENT_WORDS}
            or {t for t in tokenize(s.title) if t not in _STOPWORDS}
            for s in self.sections
        ]
        self.chapter_token_sets = [
            {t for t in tokenize(s.chapter_title) if t not in _STOPWORDS and t not in META_INTENT_WORDS}
            for s in self.sections
        ]
        self.handbook_vocab: set[str] = set().union(*self.section_token_sets) if self.section_token_sets else set()
        self.by_id = {s.section_id: s for s in self.sections}

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        """Rank active handbook sections for a single query."""
        expanded = expand_tokens(query, self.abbreviations)
        expanded_set = {t for t in expanded if t not in _STOPWORDS}
        domain_query_set = {t for t in expanded_set if t not in META_INTENT_WORDS}
        has_meta_intent = bool(expanded_set & META_INTENT_WORDS) and bool(domain_query_set)
        # Filter meta-intent words out of TF-IDF text when domain terms exist so rare words like
        # "structure" do not overpower topics like "leave".
        vec_terms = [t for t in expanded if not (has_meta_intent and t in META_INTENT_WORDS)]
        expanded_text = " ".join(vec_terms) if vec_terms else query
        raw_vec_query = " ".join(
            t for t in tokenize(query) if not (has_meta_intent and t in META_INTENT_WORDS)
        ) or query.lower()

        bm25_scores = self.bm25.score_all(expanded)
        w_sims = cosine_similarity(self.word_vec.transform([expanded_text]), self.word_matrix)[0]
        c_sims = cosine_similarity(self.char_vec.transform([raw_vec_query]), self.char_matrix)[0]
        vec_scores = [0.7 * float(w) + 0.3 * float(c) for w, c in zip(w_sims, c_sims)]

        # Check explicit section numbers mentioned in query (remapping Appendix A if needed).
        explicit_ids: set[str] = set()
        for sid in _SECTION_REF_RE.findall(query):
            explicit_ids.add(self.superseded_map.get(sid, sid))

        bm25_order = sorted(range(len(self.sections)), key=lambda i: bm25_scores[i], reverse=True)
        vec_order = sorted(range(len(self.sections)), key=lambda i: vec_scores[i], reverse=True)
        bm25_rank = {idx: r + 1 for r, idx in enumerate(bm25_order)}
        vec_rank = {idx: r + 1 for r, idx in enumerate(vec_order)}

        max_bm25 = max(bm25_scores) if bm25_scores and max(bm25_scores) > 0 else 1.0
        max_vec = max(vec_scores) if vec_scores and max(vec_scores) > 0 else 1.0

        hits: list[RetrievalHit] = []
        for idx, sec in enumerate(self.sections):
            rrf = (1.0 / (10.0 + bm25_rank[idx])) + (1.0 / (10.0 + vec_rank[idx]))
            norm_blend = 0.5 * (bm25_scores[idx] / max_bm25) + 0.5 * (vec_scores[idx] / max_vec)
            # Only reward if there is genuine signal in at least one retriever.
            if bm25_scores[idx] == 0.0 and vec_scores[idx] < 0.04:
                score = 0.0
            else:
                score = 0.6 * rrf + 0.4 * norm_blend
                t_set = self.title_token_sets[idx]
                if t_set:
                    match_set = domain_query_set if domain_query_set else expanded_set
                    title_cov = len(t_set & match_set) / len(t_set)
                    score += 0.22 * title_cov
                if has_meta_intent and self.chapter_token_sets[idx]:
                    chap_cov = len(self.chapter_token_sets[idx] & domain_query_set) / len(self.chapter_token_sets[idx])
                    score += 0.14 * chap_cov
                if sec.section_id in explicit_ids:
                    score += 0.35
            hits.append(
                RetrievalHit(
                    section=sec,
                    score=score,
                    bm25_score=bm25_scores[idx],
                    vector_score=vec_scores[idx],
                )
            )

        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]
