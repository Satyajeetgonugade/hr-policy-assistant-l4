# AZ4C Campus Assignment, Level 4: HR policy assistant

Welcome. This is the level 4 problem in AZ4C's campus drive. It should take **about 15 to 20 hours**, and you have
**4 days** to submit it. You only need free tools: Python 3.10 or newer, Git and a GitHub account. A free local
model (Ollama) is optional.

Level 4 is hard on purpose. **An unfinished solution with clear reasoning can score more than a finished level 1.**
If you run out of time, stop, and write down what works, what doesn't, and what you would do next.

> **Keep the `assistant` folder and its function names as they are.** Our hidden tests run your code through
> them, so a renamed or moved folder can't be graded. Add your own files and modules around them. We grade
> one problem: if you started another level first, delete that level's folder before you hand in.

## The business problem

Tarangini Softworks (a made-up company) has 1,200 employees and a long employee handbook: 25 chapters, over 100
numbered sections, tables and appendices. Every day HR answers
the same questions: "How many leaves do I have?", "Can I work from home on Friday?", "What is the hotel limit in
Pune?". The answers are all in the handbook, but nobody reads it.

HR wants an assistant that:

1. answers **only from the handbook**, never from general knowledge;
2. says **which section** the answer comes from (for example "4.2 Earned leave"), so people can check it;
3. replies **"Please ask HR"** when the handbook doesn't cover the question, instead of guessing.

A wrong answer here is worse than no answer: an employee who is told the wrong notice period can lose money.

## Get started

```bash
python data/generate.py --me your.email@example.com   # use the email your invitation was sent to
pip install -r requirements.txt
python -m pytest            # the sample tests: they fail until you write your code
```

`generate.py` makes **your own** `data/handbook.md` and `data/sample_qa.json`. Every student's handbook has
different numbers, so please use the email your invitation was sent to.

Read the handbook before you write code. Look for the tricky parts: an old policy replaced by a new one, exceptions,
tables, sections that look alike, worked examples.

## Step 1: research first (RESEARCH.md)

Before you build, find out how this is usually done, and fill in `RESEARCH.md` (one page). Compare at least:

- **Chunking:** how to split a long document (by heading, by fixed size, with overlap...). What goes wrong with each?
- **Retrieval:** keyword search (for example BM25), vector search (embeddings), and hybrid (both). Which fits a
  handbook full of numbers and section names?
- **Stopping made-up answers:** how does your assistant know when the handbook doesn't answer the question?
- **Your test set:** write **at least 20 questions** with the right answer and section (include some the handbook
  does not cover, and some phrased differently from the handbook). Report your own accuracy on them.

## Step 2: build the assistant

Write `answer(question)` in `assistant/qa.py`. Its docstring is the contract:

```python
answer("How many earned leaves do I get?")
# {"answer": "You get 18 days of earned leave a year.", "section": "4.2 Earned leave"}

answer("Does the company pay for my gym?")
# {"answer": "The handbook does not cover this. Please ask HR.", "section": None}
```

You choose the method. Some options:

- **No model:** keyword retrieval plus rules to pull out the right sentence. Free, fast, and you can explain every
  answer.
- **With a model:** retrieve the right sections, then ask a model to answer from them only. `assistant/llm.py` calls
  any OpenAI-compatible endpoint (Ollama on your laptop is free; Azure for Students also works). Read its docstring.

You may use any library (list it in `requirements.txt`). Two rules:

- Always read the handbook with `load_handbook()`: we test on a handbook you have not seen (same sections, different
  numbers), so answers typed into your code will be wrong.
- We test with **our own model settings** (`LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`), so don't hard-code yours, and
  never commit an API key.

## Deliverables

1. A **public GitHub repository** with your code, your own tests in `tests/`, and this README with your notes below.
2. `RESEARCH.md`, filled in.
3. A **video of at most 5 minutes** (screen and voice): run your assistant on a few questions, including one it
   should refuse, and explain one design choice in your own words. Upload it unlisted to YouTube, Loom or Google
   Drive.

## How we score (100 points, plus a level 4 bonus of 15)

| Part | Points |
| --- | --- |
| Hidden tests: 30 questions on a handbook you haven't seen (right fact, right section, "ask HR" when it isn't there) | 50 |
| RESEARCH.md: what you compared, what you chose and why, your accuracy on your own test set | 15 |
| Video | 15 |
| Code quality | 10 |
| Your own tests | 5 |
| README notes and an honest AI-use note | 5 |

In the hidden tests, **a made-up answer to a question the handbook doesn't cover costs you points**; "Please ask HR"
does not. Some questions are phrased differently from the handbook, some have two parts, and some try to trick the
assistant.

## Rules

- Your own work. AI tools (ChatGPT, Copilot, others) are allowed: say how you used them in your notes. Be honest: it
  counts, and you must be able to explain your code in the video.
- Don't edit the generated data files. Don't commit API keys.

## Submit

Push your work to a public GitHub repository, then use the submit link in your invitation email to send us the
repository link and the video link before the deadline.

## Your notes

### How to run on this machine (or another / fresh machine)

**Prerequisites:** Python 3.10+ (tested on Python 3.13.3) and Git.

1. **Clone the repository** (when running on another machine):
   ```bash
   git clone https://github.com/Satyajeetgonugade/hr-policy-assistant-l4.git
   cd <your-repo>
   ```
2. **Create and activate a virtual environment** *(recommended on a fresh machine)*:
   - Windows (PowerShell):
     ```powershell
     python -m venv .venv
     .venv\Scripts\Activate.ps1
     ```
   - macOS / Linux (bash/zsh):
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```
3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
4. **Generate your personalized handbook and sample QA** *(required before running tests or app, since generated `data/` files are git-ignored)*:
   ```bash
   python data/generate.py --me satyajeetgonugade3600@gmail.com
   ```
   *(Evaluators can also point to any unseen handbook via `HANDBOOK_PATH=/path/to/handbook.md`.)*
5. **Run all 19 automated tests** (`test_sample.py`, `test_assistant.py`, `test_web.py`):
   ```bash
   python -m pytest -v
   ```
6. **Run the 35-question research benchmark** (reproduces all numbers in `RESEARCH.md`):
   ```bash
   python scripts/evaluate_research.py
   ```
7. **Run the employee web portal**:
   ```bash
   python app.py
   ```
   Open `http://127.0.0.1:8000` in your browser to ask questions interactively and inspect cited handbook sections.
8. **Run the interactive CLI demo showcase** (or ask a one-off question):
   ```bash
   python scripts/demo.py
   python -c "from assistant import answer; print(answer('What is the hotel limit for grade G2 in Mumbai?'))"
   ```

**Optional LLM mode (Ollama / Azure / OpenAI-compatible):**
- Without an LLM server running, the assistant automatically uses its deterministic Hybrid Retrieval + Table/Overview Extractor + Guardrails pipeline.
- When `LLM_BASE_URL` / `LLM_API_KEY` are set (as during AZ4C hidden evaluation) or local Ollama (`http://localhost:11434/v1`) is running, `assistant/llm_qa.py` automatically calls `assistant/llm.py` over the top retrieved active sections and verifies JSON validity, `< 800` char length, and zero Appendix A citations.
  - PowerShell example:
    ```powershell
    $env:LLM_BASE_URL="http://localhost:11434/v1"
    $env:LLM_MODEL="llama3.2"
    python app.py
    ```
  - Linux / macOS example:
    ```bash
    export LLM_BASE_URL="http://localhost:11434/v1"
    export LLM_MODEL="llama3.2"
    python app.py
    ```

### Architecture overview

- [`assistant/chunker.py`](assistant/chunker.py): Parses chapters and `### X.Y` sections from `load_handbook()`, dynamically extracts Appendix B abbreviations, and excludes superseded Appendix A policies (`A.1`–`A.4`) from active retrieval.
- [`assistant/retriever.py`](assistant/retriever.py): Combines Okapi BM25 (`3.5x` section-title boost, `0.25x` dampening on meta-intent modifiers) and `scikit-learn` TF-IDF word `(1,2)` + char `(3,5)` n-gram cosine similarity via Reciprocal Rank Fusion (RRF), HR synonym/Appendix B expansion, chapter-title matching, and two-part query splitting.
- [`assistant/guardrails.py`](assistant/guardrails.py): Strips prompt-injection attempts (`sanitize_question`) and enforces subject grounding (`is_question_grounded`) to avoid false-positive answers on out-of-scope traps.
- [`assistant/extractor.py`](assistant/extractor.py): Parses markdown tables (grade lookups and dynamic Mumbai/Delhi/Bengaluru percentage uplifts in Section 6.2), synthesizes multi-section chapter overviews (`maybe_synthesize_overview` for queries like `"give me leave structure"`), keeps answers `< 800` chars, and handles multi-part questions citing Part 1's section.
- [`assistant/llm_qa.py`](assistant/llm_qa.py): Optional grounded LLM synthesis via `assistant/llm.py` with JSON schema validation, Appendix A rejection, and automatic deterministic fallback on failure.
- [`app.py`](app.py) and [`web/index.html`](web/index.html): Zero-dependency employee web portal (`GET /`, `GET /api/health`, `GET /api/sections`, `POST /api/ask`) calling `assistant.answer()` directly.

### What was hard and how I solved it

1. **Table parsing & city uplift arithmetic (Sections 6.2 and 8.1):** Early sentence extraction returned raw markdown pipe lines or missed the metro uplift. I added a markdown table parser in `assistant/extractor.py` that matches specific grades (`G1`–`G4`), dynamically parses the uplift percentage from the handbook text, computes uplifted hotel limits (e.g., `₹5,000` -> `₹6,000` for Mumbai), and summarizes all grades when no specific grade is named.
2. **Chapter-title pollution (`13.4` beating `13.1` on *"How long is probation?"*):** Chapter 13's title contains *"Probation"*, which caused `13.4 Long service awards` to outrank `13.1 Probation` because `"long"` matched the query. Separating `section.title` (`3.5x`) from `chapter_title` (`0.6x`) in BM25 and adding a section-title coverage bonus fixed this cleanly.
3. **Intent vs. literal-word traps (*"give me leave structure"* vs *"what is the salary structure?"*):** Because `"structure"` only appeared in `17.2 Salary structure`, exact-word BM25 initially returned salary structure for `"give me leave structure"` (and even `all-MiniLM-L6-v2` embeddings confused `"leave"` with `8.5 Exit interview`). Treating overview words (`structure`, `overview`, `types`, `summary`, `breakdown`) as `META_INTENT_WORDS` (`0.25x` BM25 dampening + excluded from title hijack) and adding `maybe_synthesize_overview` resolved both queries cleanly.
4. **Partial-keyword out-of-scope traps:** Questions like *"Does the company provide free lunch?"* and *"What is the Wi-Fi password for the office?"* share high-IDF words (`"free"`, `"wi-fi"`, `"password"`) with unrelated sections (`19.5`, `5.5`, `9.6`). Adding subject-level grounding checks in `assistant/guardrails.py` plus strict verification in `assistant/llm_qa.py` prevents fabricated answers.
5. **Two-part questions and prompt injections:** Splitting compound questions (`split_query_parts`) preserves Part 1's section as the primary citation while answering both parts, and `sanitize_question` strips adversarial overrides before retrieval.

### What I would improve with more time

- Add a lightweight local NLI entailment verifier so out-of-scope action verbs paired with handbook nouns (like *"Can I donate my unused leave to a colleague?"*) are reliably rejected even when running offline without an LLM.
- Follow cross-references automatically (e.g., `8.3 Full and final settlement` referencing `4.2 Earned leave` payout rules) when a question spans linked sections.

### How I used AI tools

I used AI coding assistance (Antigravity / Gemini) iteratively across the workflow:
- **Design & Research:** Brainstormed chunking boundaries, hybrid RRF scoring, meta-intent separation, prompt-injection patterns, and out-of-scope trap categories (`RESEARCH.md`).
- **Implementation & Refactoring:** Drafted the modular `assistant/` pipeline (`chunker.py`, `retriever.py`, `guardrails.py`, `extractor.py`, `llm_qa.py`) plus the stdlib web portal (`app.py`, `web/index.html`), and iterated on edge cases surfaced by testing (table separator regex, chapter-title weighting, and overview intent queries).
- **Testing & Verification:** Built the 35-question adversarial benchmark (`tests/benchmark_qa.json`), `scripts/evaluate_research.py`, `tests/test_assistant.py`, and `tests/test_web.py` (including unseen-handbook `$HANDBOOK_PATH` tests and mocked LLM fallback tests). Every claim, metric, and module behavior was verified directly by running `pytest` and inspecting the code so I can explain every line.


