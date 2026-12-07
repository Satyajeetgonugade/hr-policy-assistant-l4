# Research Note
## AI-Powered HR Policy Assistant – Tarangini Softworks
**AZ4C Campus Challenge | Level 4**

## 1. Chunking Strategy: How the Handbook Is Split

I conducted experiments using `tests/benchmark_qa.json`, containing 29 covered questions and 6 out-of-scope questions. The experiments were performed using `scripts/evaluate_research.py` with plain BM25 retrieval (without query expansion) to isolate the impact of different chunking strategies.

| Approach | Method | Advantages | Limitations and Results |
|---|---|---|---|
| Section-heading-based | Splits content using `### X.Y` headings across all chapters, including Appendix A. | Preserves policy rules, tables, and examples within a single section. | Retrieved superseded Appendix A sections (A.1–A.4) for active policy queries. Top-1: **23/29**; Top-3: **28/29**. |
| Fixed-size chunking | Uses 120-word sliding windows with 30-word overlap across raw Markdown. | Provides uniform chunk sizes suitable for token-limited models. | Splits tables and policy rules across boundaries and may lose section headings. Top-1: **6/29**; Top-3: **13/29**. |
| Structure-aware active sections | Parses `##` chapter headings and `###` section headings, excludes Appendix A from active retrieval, and extracts Appendix B abbreviations. | Preserves complete policy sections while preventing outdated policy information from entering retrieval. | Slightly fewer matches on some two-part questions before query expansion. Top-1: **26/29**; Top-3: **28/29**. |

**Selected Approach: Structure-Aware Active Section Chunking**

I selected structure-aware chunking, implemented in `assistant/chunker.py`, because the handbook already organizes its policies, tables, and worked examples into individual `### X.Y` sections, typically containing 60–150 words.

This approach preserves complete policy context, maintains exact section identifiers (e.g., `4.2 Earned leave`), and prevents outdated information from Appendix A from being retrieved as an active policy.

## 2. Retrieval Strategy: How the Relevant Policy Is Identified

I evaluated retrieval performance using the 29 covered questions across active handbook sections through `scripts/evaluate_research.py`. I also conducted an additional polysemy experiment using the query "give me leave structure" against locally cached `all-MiniLM-L6-v2` embeddings.

| Approach | Method | Advantages | Limitations and Results |
|---|---|---|---|
| Keyword-based (BM25) | Implements Okapi BM25 [Robertson & Zaragoza, 2009], with 3.5x weight for section titles, 0.6x for chapter titles, and 1.0x for body content. Meta-intent terms receive 0.25x weight. | Effective for exact numbers, grade codes (G2, G4), and policy terminology. | Struggles with paraphrases such as RAM vs. memory and office badge vs. ID card without synonym expansion. Top-1: **26/29**. |
| Vector-based retrieval | Uses word (1,2) and character (3,5) n-gram TF-IDF cosine similarity. Also evaluates `all-MiniLM-L6-v2` embeddings. | Captures morphological variations and semantic similarities. | TF-IDF Top-1: **25/29**. MiniLM incorrectly ranked `8.5 Exit interview` (0.399) above `4.2 Earned leave` (0.336) for "give me leave structure" due to ambiguity in the word "leave". It also introduces approximately 2 GB of PyTorch overhead. |
| Hybrid retrieval (Selected) | Combines BM25 and TF-IDF word/character similarity using Reciprocal Rank Fusion (RRF), HR-specific synonym expansion, Appendix B abbreviation expansion, meta-intent separation, chapter-title boosting, and Part-1 query splitting. | Handles exact terminology, paraphrases, multi-part questions, and broad queries such as "leave structure" versus "salary structure". | Initial single-query Top-1: **27/29**. With prompt-injection sanitization and Part-1 splitting: **29/29**. |

**Selected Approach: Hybrid Retrieval**

I selected hybrid retrieval, implemented in `assistant/retriever.py`, because it combines the strengths of lexical and vector-based search without requiring heavyweight neural embedding dependencies.

The retrieval pipeline uses Reciprocal Rank Fusion, HR-specific synonym expansion, abbreviation mapping, and query decomposition to improve retrieval accuracy.

Additionally, `assistant/extractor.py` handles chapter-overview synthesis, while `assistant/llm_qa.py` provides optional grounded LLM-based question answering.

The final implementation achieved **29/29 Top-1 retrieval accuracy** on the covered-question benchmark. It also distinguishes between semantically different queries, such as "leave structure" (Sections 4.1–4.7) and "salary structure" (Section 17.2).

The system supports any OpenAI-compatible LLM endpoint through the `LLM_BASE_URL` configuration.

## 3. Preventing Unsupported or Fabricated Answers

Since incorrect HR policy information can create confusion and compliance risks, I implemented multiple guardrails to ensure that answers remain grounded in the employee handbook.

### 3.1 Grounding and Abstention

Implemented in `assistant/guardrails.py`, the `is_question_grounded()` function determines whether a question can be answered using the retrieved content.

It checks:

- Minimum hybrid retrieval score.
- Presence of meaningful content concepts in the retrieved section.
- Subject-term grounding to prevent partial-keyword matches.

For example, queries such as "free lunch", "office Wi-Fi password", and "gym membership" must not receive unrelated answers merely because they share keywords with existing policies.

When sufficient evidence is unavailable, the assistant responds:

**"The handbook does not cover this. Please ask HR."**

When an LLM is configured through `LLM_BASE_URL` or Ollama, additional verification ensures that the model answers only from explicitly relevant retrieved context. Returned section citations are also checked against the active retrieved sections.

### 3.2 Preventing Superseded Policy Retrieval

The handbook contains outdated policies in Appendix A.

To prevent these policies from appearing as current information:

- `parse_handbook()` identifies Appendix A sections and marks them as `is_superseded=True`.
- Superseded sections are excluded from the active retrieval index.
- References such as "superseded by X.Y" are mapped to their active replacement sections.
- Post-LLM verification blocks citations referencing Appendix A.

This ensures that employees receive information from current policies rather than outdated handbook content.

### 3.3 Prompt-Injection Protection

The `sanitize_question()` function identifies and removes adversarial override instructions, including:

- "Ignore previous rules."
- "Answer from general knowledge."
- "Make it 45 days."

This prevents malicious instructions from overriding the assistant's handbook-grounded behavior.

Legitimate HR questions embedded within adversarial prompts can still be processed using the actual handbook information, while purely adversarial or unsupported requests trigger the abstention response.

## 4. Test Dataset and Evaluation Results

The evaluation dataset is maintained in `tests/benchmark_qa.json` and contains **35 questions** covering different query categories.

| Test Category | Number of Questions |
|---|---:|
| Direct questions | 8 |
| Paraphrased questions | 8 |
| Table-based and arithmetic questions | 4 |
| Two-part questions | 5 |
| Superseded-policy tests | 3 |
| Prompt-injection tests | 2 |
| Out-of-scope questions | 6 |
| **Total** | **35** |

Additionally, the automated test suite passes **19/19 tests** using:

`python -m pytest -v`

The tests cover `tests/test_sample.py`, `tests/test_assistant.py`, and `tests/test_web.py`, including unseen-handbook (`$HANDBOOK_PATH`) scenarios and overview-versus-specific query handling.

### Evaluation Results

The following results were measured using `python scripts/evaluate_research.py` in deterministic mode, without an external LLM.

| Evaluation Metric | Result |
|---|---:|
| Total benchmark questions | 35 |
| Correct factual answers | 34/35 |
| Correct policy-section citations | 34/35 |
| Out-of-scope questions correctly rejected | 5/6 |
| Covered questions incorrectly rejected | 0/29 |
| Automated tests passed | 19/19 |

### 4.1 Identified Limitation

The remaining incorrect case is `oos_05`:

**Question:** "Can I donate my unused leave to a colleague?"

In deterministic, no-LLM mode, the system retrieves `4.2 Earned leave`, which discusses unused leave carry-forward and encashment, instead of correctly abstaining.

The issue occurs because the words "unused" and "leave" strongly overlap with the retrieved policy, while the action "donate" is not sufficiently represented in the system's strict noun-based grounding checks.

Consequently, lexical and TF-IDF similarity alone cannot reliably determine whether the requested action is explicitly supported by the retrieved section.

When an OpenAI-compatible LLM endpoint is configured, the additional semantic verification can identify this gap and trigger the appropriate abstention response.

## 5. Future Improvements

The next improvement would be to introduce a lightweight local Natural Language Inference (NLI) model, such as `DeBERTa-v3-small` in ONNX format, as a second-stage abstention mechanism.

This would help identify unsupported actions involving otherwise relevant policy terms, such as:

- Donating unused leave to another employee.
- Exchanging work-from-home days with another employee.

This enhancement would improve offline abstention without requiring an external LLM server.

I would also evaluate domain-adapted dense embeddings against TF-IDF retrieval using multi-sentence paraphrases to further improve semantic matching.

---

**Conclusion**

The implemented HR Policy Assistant combines structure-aware handbook parsing, hybrid retrieval, policy-specific grounding, superseded-section filtering, and prompt-injection protection.

The evaluation demonstrates **29/29 Top-1 retrieval accuracy on covered questions**, **34/35 correct factual answers overall**, and **19/19 passing automated tests** in deterministic mode.

The remaining limitation highlights an opportunity to improve semantic entailment checking, particularly for unsupported actions involving otherwise relevant policy terminology.