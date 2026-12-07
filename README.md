# HR Policy Assistant

A grounded question-answering assistant and interactive employee web portal for the **Tarangini Softworks Employee Handbook** (25 chapters, 100+ sections, markdown tables, and appendices).

Instead of guessing from general knowledge, the assistant answers strictly from the handbook, cites the exact policy section, avoids superseded policies, resists prompt-injection attempts, and replies **"The handbook does not cover this. Please ask HR."** whenever a topic is not covered.

---

## Key Features

- **Handbook-Only Grounding:** Answers questions exclusively from the active handbook via `assistant.answer(question)` and returns:
  ```python
  {"answer": "Every employee gets 15 days of earned leave (EL) in a leave year...", "section": "4.2 Earned leave"}
  # Or when not covered:
  {"answer": "The handbook does not cover this. Please ask HR.", "section": None}
  ```
- **Intent & Paraphrase Aware Hybrid Retrieval:** Combines section-title-weighted Okapi BM25 with `scikit-learn` word `(1,2)` and character `(3,5)` n-gram TF-IDF cosine similarity via Reciprocal Rank Fusion (RRF), domain synonyms, and Appendix B abbreviation expansion (`CL`, `EL`, `WFH`, `F&F`, `CTC`, etc.).
- **Tables, Arithmetic & Chapter Overviews:** Parses markdown tables (travel allowances by grade `G1`–`G4`, notice periods), dynamically calculates metro-city uplifts (Mumbai, Delhi, Bengaluru), handles two-part questions (citing the first part's section), and summarizes full chapters for broad overview queries like *"give me leave structure"*.
- **Safety & Anti-Hallucination Guardrails:** Filters out superseded policies (`Appendix A`), strips prompt-injection instructions, and checks subject-level grounding to prevent false-positive answers on partial keyword traps (e.g., *"free lunch"* vs. pantry tea/coffee).
- **Dual-Mode Execution (Offline Deterministic or OpenAI-Compatible LLM):** Works out of the box with zero external API keys, and automatically uses any OpenAI-compatible endpoint (`LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`, or local Ollama) when configured, with strict output verification and automatic fallback.
- **Interactive Employee Web Portal:** Zero-dependency web UI (`app.py` + `web/index.html`) where employees can ask questions, test examples, and click cited section pills to inspect the exact handbook source text.

---

## Project Structure

```text
.
├── app.py                        # Stdlib HTTP server for the employee web portal
├── conftest.py                   # Ensures project root is on sys.path during pytest
├── requirements.txt              # Python dependencies (pytest, scikit-learn)
├── RESEARCH.md                   # Chunking, retrieval, guardrail research & accuracy metrics
├── assistant/
│   ├── __init__.py               # Exports answer(question)
│   ├── qa.py                     # Main pipeline orchestrator + $HANDBOOK_PATH cache
│   ├── chunker.py                # Chapter/section parser, Appendix A filter, Appendix B abbreviations
│   ├── retriever.py              # Hybrid BM25 + TF-IDF RRF retriever, synonyms, part-1 splitter
│   ├── guardrails.py             # Prompt-injection sanitizer & subject-grounding abstention gate
│   ├── extractor.py              # Table parser, metro uplift calculator, chapter overview & extractor
│   ├── llm_qa.py                 # Optional grounded LLM synthesis + JSON/section verifier
│   └── llm.py                    # OpenAI-compatible chat completions client (stdlib urllib)
├── data/
│   └── generate.py               # Deterministic handbook & sample QA generator
├── scripts/
│   ├── demo.py                   # CLI showcase across 7 representative question types
│   └── evaluate_research.py      # Reproducible benchmark script for RESEARCH.md metrics
├── tests/
│   ├── benchmark_qa.json         # 35-question evaluation suite (direct, paraphrased, traps, OOS)
│   ├── test_sample.py            # Generated sample QA tests
│   ├── test_assistant.py         # Unit, adversarial, unseen-handbook, and LLM fallback tests
│   └── test_web.py               # HTTP handler and API endpoint tests
└── web/
    └── index.html                # Single-page employee Q&A and handbook reference UI
```

---

## How to Run (On This Machine or Any Fresh Machine)

**Prerequisites:** Python 3.10+ (tested on Python 3.13.3) and Git.

### 1. Clone the Repository
```bash
git clone https://github.com/Satyajeetgonugade/hr-policy-assistant-l4.git
cd hr-policy-assistant-l4
```

### 2. Create and Activate a Virtual Environment *(recommended on a fresh machine)*
- **Windows (PowerShell):**
  ```powershell
  python -m venv .venv
  .venv\Scripts\Activate.ps1
  ```
- **macOS / Linux (bash/zsh):**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  ```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Generate the Handbook Dataset
`data/handbook.md` and `data/sample_qa.json` are generated locally and excluded by `.gitignore`. Generate them with any email seed before running tests or the web app:
```bash
python data/generate.py --me satyajeetgonugade3600@gmail.com
```
*(You can also point the assistant to any custom Markdown handbook using the `HANDBOOK_PATH` environment variable.)*

### 5. Run the Automated Test Suite
Runs all 19 tests across `tests/test_sample.py`, `tests/test_assistant.py`, and `tests/test_web.py`:
```bash
python -m pytest -v
```

### 6. Run the Research Evaluation Benchmark
Reproduces the chunking, retrieval, and 35-question accuracy numbers reported in `RESEARCH.md`:
```bash
python scripts/evaluate_research.py
```

### 7. Launch the Employee Web Portal
```bash
python app.py
```
Then open **http://127.0.0.1:8000** in your browser to ask questions and click cited sections to inspect the source handbook text.

### 8. Run the CLI Demo or Ask a Single Question
```bash
python scripts/demo.py
python -c "from assistant import answer; print(answer('What is the hotel limit for grade G2 in Mumbai?'))"
```

---

## Optional LLM Configuration

By default (when no local or remote LLM server is configured), the assistant runs in fast, offline deterministic mode. To enable LLM-grounded answer synthesis over the retrieved handbook sections, set `LLM_BASE_URL`, `LLM_MODEL`, and (if required) `LLM_API_KEY`:

- **Windows (PowerShell):**
  ```powershell
  $env:LLM_BASE_URL="http://localhost:11434/v1"
  $env:LLM_MODEL="llama3.2"
  python app.py
  ```
- **macOS / Linux (bash/zsh):**
  ```bash
  export LLM_BASE_URL="http://localhost:11434/v1"
  export LLM_MODEL="llama3.2"
  python app.py
  ```
Never hard-code or commit API keys (`.env` files are ignored by `.gitignore`).

---

## Technical Challenges & Solutions

1. **Markdown table parsing & city-uplift math (Sections 6.2 & 8.1):** Early sentence extraction returned raw markdown pipes or missed metro-city adjustments. A dedicated table parser in `assistant/extractor.py` matches grades (`G1`–`G4`), extracts the uplift percentage dynamically from the text, computes uplifted hotel caps (e.g., `₹5,000` → `₹6,000` in Mumbai), and summarizes all grades when no specific grade is requested.
2. **Chapter-title vs. section-title weighting (`13.4` beating `13.1`):** Chapter 13's title includes *"Probation"*, which caused `13.4 Long service awards` to outrank `13.1 Probation` on *"How long is probation?"*. Separating section-title weight (`3.5x`) from chapter-title weight (`0.6x`) in BM25 and adding a section-title coverage bonus fixed this cleanly.
3. **Intent vs. literal-word traps (*"give me leave structure"* vs. *"salary structure"*):** Because *"structure"* appeared only in `17.2 Salary structure`, keyword scoring initially matched salary structure for *"give me leave structure"* (and even `all-MiniLM-L6-v2` embeddings confused *"leave"* with `8.5 Exit interview`). Treating overview words (`structure`, `overview`, `types`, `summary`, `breakdown`) as `META_INTENT_WORDS` (`0.25x` BM25 dampening and excluded from title hijack) plus adding `maybe_synthesize_overview` resolved both queries accurately.
4. **Partial-keyword out-of-scope traps:** Questions like *"Does the company provide free lunch?"* or *"What is the Wi-Fi password for the office?"* share high-IDF tokens (*"free"*, *"wi-fi"*, *"password"*) with unrelated sections (`19.5`, `5.5`, `9.6`). Subject-level grounding checks in `assistant/guardrails.py` and strict verification in `assistant/llm_qa.py` prevent fabricated answers.
5. **Two-part questions & prompt injections:** `split_query_parts` retrieves each sub-question independently while keeping Part 1's section as the primary citation, and `sanitize_question` strips adversarial overrides before retrieval.

---

## Future Improvements

- Add a lightweight local NLI cross-encoder entailment check so out-of-scope actions on covered nouns (e.g., *"Can I donate my unused leave to a colleague?"*) are rejected reliably even in offline no-LLM mode.
- Follow explicit cross-references automatically (e.g., `8.3 Full and final settlement` referencing `4.2 Earned leave` payout rules) when a query spans linked sections.

---

## How AI Tools Were Used

AI coding assistance (Antigravity / Gemini) was used iteratively throughout development:
- **Design & Research:** Explored chunking strategies, hybrid BM25 + TF-IDF RRF fusion, meta-intent disambiguation, prompt-injection sanitization, and abstention guardrails (`RESEARCH.md`).
- **Implementation & Refactoring:** Built the modular `assistant/` package and the stdlib web portal (`app.py`, `web/index.html`), refining edge cases uncovered during testing (markdown table separator parsing, chapter-title weighting, and chapter overview synthesis).
- **Testing & Verification:** Created the 35-question benchmark (`tests/benchmark_qa.json`), evaluation runner (`scripts/evaluate_research.py`), and `pytest` suites (`tests/test_assistant.py`, `tests/test_web.py`) covering unseen `$HANDBOOK_PATH` handbooks and mocked LLM fallbacks. All reported metrics and behaviors were directly verified by running the test suite and inspecting the code.
