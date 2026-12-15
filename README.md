# 🧭 HireLens AI (`hirelens-ai`)

**Multi-Agent Hiring-Panel Simulator & GitHub Cross-Verifier powered by LangGraph, Pydantic v2, PyMuPDF, and Streamlit.**

Most AI resume reviewers fail because a single prompt gives generic praise, invents fake metrics, and assigns arbitrary scores. **HireLens AI** separates fact extraction, weighted rubric scoring, public GitHub code verification, skeptical hiring-manager critique, and zero-hallucination bullet rewriting into an explicit **LangGraph `StateGraph`** with deterministic Python guardrails.

---

## Architecture (`StateGraph`)

```mermaid
flowchart TD
    Start(["Resume PDF / Text + Job Description + Optional GitHub"]) --> Parse["1. parse_resume (PyMuPDF + Fast LLM)"]
    Parse --> Match["2. match_jd (Rubric Grading + Python Math)"]
    Parse --> GitRouter{"Has GitHub Handle?"}

    GitRouter -- "Yes" --> GitHub["3a. inspect_github (GitHub REST API + Fast LLM)"]
    GitRouter -- "No" --> SkipGit["3b. skip_github (No-Op)"]

    Match --> HM["4. hiring_manager (Reasoning LLM)"]
    GitHub --> HM
    SkipGit --> HM

    HM --> Rewrite["5. rewrite_coach (XYZ Format + Placeholders)"]
    Rewrite --> Guard["6. guardrail_check (Pure Python Metric Check)"]

    Guard -- "Invented numbers & attempts < 2" --> Rewrite
    Guard -- "Clean OR max retries" --> Compile["7. compile_report (Markdown + JSON)"]
    Compile --> End(["Interactive Streamlit Dashboard & Exports"])
```

---

## Key Engineering Highlights

- **Deterministic + LLM Hybrid Scoring (`src/nodes/match_node.py`):** Gemini grades individual JD criteria (`met`, `partial`, `missing`) with quoted evidence, while Python computes the normalized weighted percentage (`must_have 50%`, `seniority 25%`, `nice_to_have 15%`, `domain 10%`).
- **Anti-Hallucination Guardrail Loop (`src/nodes/guardrail.py`):** Compares numeric tokens in rewritten XYZ bullets against the original resume. Any fabricated metric automatically triggers a bounded retry with exact feedback instructing the model to use `[X%]` / `[N]` placeholders.
- **Layout-Aware PDF & Hidden Link Extraction (`src/tools/pdf_parser.py`):** Uses PyMuPDF (`sort=True` + `page.get_links()`) to preserve multi-column order and extract clickable GitHub URLs behind icon/label text.
- **Bounded GitHub Cross-Verifier (`src/tools/github_client.py`):** Excludes forks, caps inspection to the top 5 original repos and 1,500-char README excerpts, normalizes full GitHub URLs, and handles 404/rate limits gracefully.
- **Multi-Model Gemini Fallback & Multi-User Safety (`src/config.py`):** Supports seamless switching between **Google Gemini** (primary, with automatic failover across `gemini-3.5-flash-lite` / `gemini-3.1-flash-lite` / `gemini-3.6-flash`) and **Groq** (`openai/gpt-oss-120b`), using `contextvars.ContextVar` so visitor API keys never leak across users.
- **Interactive Light-Mode UI (`app.py`):** Live animated 7-stage LangGraph stepper (`graph.stream`), SVG circular score gauge, category progress bars, `Q1–Q5` interview prep switcher, interactive `[placeholder]` XYZ filler, and 1-click `.md` / `.json` exports.

---

## Quickstart (Local Setup)

### 1. Create Virtual Environment & Install
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### 2. Configure Environment (`.env`)
```powershell
Copy-Item .env.example .env
```
Add your free **Google AI Studio** key (`https://aistudio.google.com/apikey`) to `GOOGLE_API_KEY=` in `.env`.

*(Optional)* Switch or extend providers anytime in `.env`:
- **Fast Cloud Open-Weights (Backup):** Set `LLM_PROVIDER=groq` and `GROQ_API_KEY=...`.
- **Higher GitHub Rate Limit (5,000/hr vs 60/hr):** Set a read-only `GITHUB_TOKEN=...`.

### 3. Run the Web App
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

---

## Testing & Live Calibration Evals

- **Fast Offline Test Suite (unit tests, guardrail tests, `AppTest` UI tests):**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -v
  .\.venv\Scripts\python.exe -m ruff check .
  ```
- **Live Calibration Benchmark (`strong > partial > weak` across `data/fixtures/`):**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -m eval -v -s
  ```

---

## Deploying to Streamlit Community Cloud

1. Push this repository to GitHub (`.env` and `.venv/` are excluded by `.gitignore`).
2. Create a new app on [share.streamlit.io](https://share.streamlit.io) pointing to **`app.py`**.
3. Open **App Settings → Secrets** and add:
   ```toml
   LLM_PROVIDER = "gemini"
   GOOGLE_API_KEY = "your_google_ai_studio_api_key"
   GEMINI_FAST_MODEL = "gemini-3.5-flash-lite"
   GEMINI_REASONING_MODEL = "gemini-3.6-flash"
   GEMINI_FALLBACK_MODEL = "gemini-3.1-flash-lite"
   ```
4. Deploy—visitors can test using your hosted demo quota (capped at 5 runs per session) or paste their own temporary Gemini key in the sidebar.
