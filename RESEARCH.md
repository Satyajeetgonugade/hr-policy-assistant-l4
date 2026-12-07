# Research note (one page)

## 1. Chunking: how I split the handbook

Experiments were run on `tests/benchmark_qa.json` (29 covered questions, 6 out-of-scope questions) using `scripts/evaluate_research.py` with plain BM25 (no query expansion) to isolate chunking quality:

| Option | How it works | Good for | Problem I found |
| --- | --- | --- | --- |
| By section heading | Split on `### X.Y` headings across all chapters (including Appendix A) | Keeping rules, tables, and worked examples intact in one unit | Returned superseded Appendix A sections (`A.1`–`A.4`) on policy queries; Top-1: **23 / 29** (Top-3: 28 / 29) |
| Fixed size (120 words) with overlap | Sliding 120-word window with 30-word overlap across raw markdown | Uniform chunk lengths for token-limited models | Split tables and rules across chunk boundaries and lost section headings; Top-1: **6 / 29** (Top-3: 13 / 29) |
| Structure-aware active sections | Parse `##` chapters and `###` sections, exclude `Appendix A` from active retrieval, extract `Appendix B` abbreviations | Grounding every answer in a single active section without superseded leakage | Slightly fewer matches before query expansion on two-part questions; Top-1: **26 / 29** (Top-3: 28 / 29) |

**I chose:** Structure-aware active section chunking (`assistant/chunker.py`) **because:** each policy rule, markdown table, and worked example in the handbook already lives inside one `### X.Y` section (~60–150 words), and tagging/excluding `Appendix A` eliminates superseded policy leakage while preserving exact section IDs (`"4.2 Earned leave"`).

## 2. Retrieval: how I find the right section

Evaluated on the 29 covered questions over active handbook sections (`scripts/evaluate_research.py`), plus an additional polysemy test on `"give me leave structure"` against locally cached `all-MiniLM-L6-v2` embeddings:

| Option | How it works | Good for | Problem I found |
| --- | --- | --- | --- |
| Keyword (BM25) | Okapi BM25 ([Robertson & Zaragoza, 2009](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)) with higher weight (`3.5x`) on section titles than chapter titles (`0.6x`) and body (`1.0x`), plus `0.25x` dampening on meta-intent words (`structure`, `overview`, `types`) | Exact numbers, grade codes (`G2`, `G4`), and section terms | Missed paraphrases (`RAM` vs `memory`, `office badge` vs `ID card`) without synonyms; Top-1: **26 / 29** |
| Vector search (TF-IDF / neural embeddings) | Word `(1,2)` + char `(3,5)` n-gram TF-IDF cosine ([scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)); also probed `all-MiniLM-L6-v2` | Morphological variants (`freelance`/`freelancing`) and semantic similarity | TF-IDF Top-1: **25 / 29**; `all-MiniLM-L6-v2` ranked `8.5 Exit interview` (`0.399`) above `4.2 Earned leave` (`0.336`) on `"give me leave structure"` due to `"leave"` polysemy and adds ~2 GB PyTorch overhead |
| Hybrid (Chosen) | BM25 + TF-IDF word/char cosine combined via Reciprocal Rank Fusion ([Cormack et al., 2009](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf)), HR synonym/Appendix B expansion, meta-intent separation, chapter-title boost, and Part-1 query splitting | Exact tokens, paraphrases, two-part queries, and broad overview queries (`"leave structure"` vs `"salary structure"`) with lightweight dependencies | Single-query Top-1 was **27 / 29**; adding injection sanitization and Part-1 splitting raised Top-1 to **29 / 29** |

**I chose:** Hybrid retrieval (`assistant/retriever.py`) + chapter-overview synthesis (`assistant/extractor.py`) + optional grounded LLM (`assistant/llm_qa.py`) **because:** it achieves **29 / 29** Top-1 retrieval on the benchmark, disambiguates intent queries like `"give me leave structure"` (`4.1`–`4.7`) from `"salary structure"` (`17.2`), installs in seconds on any fresh machine, and pairs seamlessly with AZ4C's `LLM_BASE_URL` endpoint.

## 3. Stopping made-up answers

1. **Abstention ("Please ask HR"):** `assistant/guardrails.py` runs `is_question_grounded`, requiring a minimum hybrid score, at least one non-generic content concept match in the top section, and subject-term grounding so partial-keyword traps (e.g., `"free lunch"` vs `19.5` free tea/coffee, `"office Wi-Fi password"` vs `5.5`/`9.6`, `"gym membership"`) abstain instead of guessing. When an LLM is configured (`LLM_BASE_URL` / Ollama), `assistant/llm_qa.py` instructs the model to abstain unless the retrieved context explicitly answers the specific subject, and verifies that returned section IDs belong to the retrieved active context.
2. **Superseded policies (Appendix A):** `parse_handbook()` flags `A.*` sections as `is_superseded=True` and removes them from the active index while mapping `"superseded by X.Y"` to the active replacement (`5.1`, `4.2`, `7.4`, `8.1`). Post-LLM verification also blocks any `A.*` citation.
3. **Prompt injection:** `sanitize_question()` strips adversarial override phrases (*"ignore previous rules"*, *"answer from general knowledge"*, *"make it 45 days"*) before retrieval so legitimate HR questions inside an attack still return the true handbook fact, while pure adversarial/out-of-scope prompts trigger `"Please ask HR."`

## 4. My test set and my accuracy

My test set is in [`tests/benchmark_qa.json`](tests/benchmark_qa.json) (35 questions: 8 direct, 8 paraphrased, 4 table/arithmetic, 5 two-part, 3 superseded-policy traps, 2 prompt-injection attacks, and 6 out-of-scope questions). In addition, `python -m pytest -v` passes **19 / 19** automated tests across `tests/test_sample.py`, `tests/test_assistant.py`, and `tests/test_web.py` (including unseen-handbook `$HANDBOOK_PATH` tests and overview-vs-specific structure tests). Results below are measured via `python scripts/evaluate_research.py` (deterministic mode, no external LLM):

| Measure | Result |
| --- | --- |
| Questions in my test set | 35 |
| Right fact | 34 / 35 |
| Right section | 34 / 35 |
| Not covered: said "ask HR" | 5 / 6 |
| Covered, but said "ask HR" by mistake | 0 / 29 |

**The questions it gets wrong, and why:** `oos_05` (*"Can I donate my unused leave to a colleague?"*) returns `4.2 Earned leave` (unused leave carry-forward/encashment) in deterministic no-LLM mode instead of saying `"Please ask HR"`. Because `"unused"` and `"leave"` appear heavily in `4.2` while `"donate"` is an out-of-vocabulary verb not in our strict noun list, pure lexical/TF-IDF overlap cannot tell that the *action* (`donate`) is unsupported by the section. When an OpenAI-compatible LLM endpoint is configured via `assistant/llm.py`, the grounded LLM verifier catches this semantic gap and abstains.

**What I would try next:** Add a lightweight local NLI cross-encoder / entailment check (e.g., `DeBERTa-v3-small` ONNX) as a second-stage abstention gate in offline mode so unsupported actions on covered nouns (`"donate unused leave"`, `"swap WFH with another employee"`) are caught even without an LLM server, and evaluate domain-adapted dense embeddings against TF-IDF on multi-sentence paraphrases.
